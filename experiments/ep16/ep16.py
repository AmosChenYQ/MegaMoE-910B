import os,json,glob,time,statistics,sys,gc
from pathlib import Path
import torch, torch_npu as n, torch.distributed as dist
from safetensors import safe_open
import mega_moe as mm
import vllm_ascend.vllm_ascend_C
from torch.nn import functional as F

BF=torch.bfloat16
L=int(os.environ['LOCAL_RANK'])
R=int(os.environ['RANK'])
N=16
def log(*args):
    if R==0: print(*args,flush=True)
def ag(x):
    out=x.new_empty((x.shape[0]*N,*x.shape[1:]))
    dist.all_gather_into_tensor(out,x)
    return out
def nz(w):
    return n.npu_format_cast(w.transpose(-1,-2).contiguous(),29)

def read(d,e):
    ix=json.load(open(d+'/quant_model_weights.safetensors.index.json'))['weight_map']
    handles={}
    def get(name):
        key='layers.10.'+name
        f=ix[key]
        if f not in handles: handles[f]=safe_open(d+'/'+f,framework='pt')
        return handles[f].get_tensor(key)
    def expert(name):
        def one(i):
            p=f'ffn.{name}.w{i}.weight'
            a,b=get(p),get(p+'_scale').view(-1)
            assert a.dtype==torch.int8 and not get(p+'_offset').count_nonzero()
            return a,b
        g,u,w=one(1),one(3),one(2)
        return [torch.cat([g[0],u[0]]),torch.cat([g[1],u[1]]),*w]
    routed=[expert(f'experts.{i}') for i in range(e*R,e*(R+1))]
    def pack(a,b,c,f):
        return (a.npu(),b.to(BF).float().npu()),(c.npu(),f.to(BF).float().npu())
    rw=pack(*(torch.stack(t) for t in zip(*routed)))
    sw=pack(*expert('shared_experts'))
    gate,bias,norm=[get(k).float().clone() for k in ['ffn.gate.weight','ffn.gate.bias','ffn_norm.weight']]
    return rw,sw,gate,bias,norm,get('ffn.gate.bias_vl').clone().npu() if d=='/v41' else None

def inputs(t,H,K,gate,bias,norm):
    gen=torch.Generator().manual_seed(int(os.getenv('SEED','910000'))+R)
    x=torch.randn(t,H,generator=gen)
    x=(F.normalize(x)*H**0.5*norm).to(BF)
    return x.npu(),(x.float()@gate.T).npu()

def bench(d,sizes,local,pair,mc):
    cfg=json.load(open(d+'/config.json'))
    cfg=cfg.get('text_config',cfg)
    H,I,E,K,sh,limit,factor=[cfg[k] for k in ['hidden_size','moe_intermediate_size','n_routed_experts','num_experts_per_tok','n_shared_experts','swiglu_limit','routed_scaling_factor']]
    e=E//N
    assert sh==1 and E==e*N and cfg['scoring_func']=='sqrtsoftplus'
    log('CONFIG',d,H,I,E,K,sh,limit,factor)
    rw,sw,gate,bias,norm,vision=read(d,e)
    ma=mm.transform_weights_for_mega_moe(*rw)
    # Both nodes see the same shared expert, so each contributes half.
    ms=mm.transform_weights_for_mega_moe(sw[0],(sw[1][0],sw[1][1]*0.5))
    w1,w2=nz(rw[0][0]),nz(rw[1][0])
    s1,s2=rw[0][1],rw[1][1].to(BF)
    v1,v2=nz(sw[0][0]),nz(sw[1][0])
    u1,u2=sw[0][1].to(BF),sw[1][1].to(BF)
    del rw,sw
    dist.barrier()
    buf=mm.SymmBuffer(local,E//2,2*max(sizes),K,H,I,sh)
    name=mc._get_backend(torch.device('npu')).get_hccl_comm_name(R)
    log('BUFFER',buf.num_bytes,name)
    aux=torch.npu.Stream()
    main=torch.npu.current_stream()
    emap=torch.full((E,),-1,dtype=torch.int32,device='npu')
    emap[R*e:(R+1)*e]=torch.arange(e,dtype=torch.int32,device='npu')
    correction=bias.npu()
    def select(logits,tids):
        weights,which,_=torch.ops._C_ascend.moe_gating_top_k_hash(
            x=logits,k=K,bias=correction,input_ids=tids,tid2eid=None,k_group=1,group_count=1,
            routed_scaling_factor=1.,eps=1e-20,group_select_mode=1,renorm=0,norm_type=2,
            out_flag=False,bias_vl=vision,image_sentinel_lo=129257,image_sentinel_count=5)
        return weights.float(),which.int()
    for t in sizes:
        log("SIZE",t)
        x,logits=inputs(t,H,K,gate,bias,norm)
        tids=torch.ones(t,dtype=torch.long,device='npu') if vision is not None else None
        p,idx=select(logits,tids)
        pa,ia=select(ag(logits),ag(tids) if tids is not None else None)
        assert torch.equal(ag(idx),ia) and torch.allclose(ag(p),pa,atol=1e-5)
        assert (p.sum(1)-1).abs().max().item()<1e-4
        out=torch.empty_like(x)
        def baseline():
            q,s=n.npu_dynamic_quant(x)
            xg=ag(q)
            lg=ag(logits)
            sg=ag(s)
            pg,ig=select(lg,ag(tids) if tids is not None else None)
            mask=emap[ig]!=-1
            weights=pg*mask
            z,row,counts,sc=n.npu_moe_init_routing_v2(xg,ig,scale=sg,active_num=N*t*K,
                expert_num=E,expert_tokens_num_type=1,expert_tokens_num_flag=True,
                active_expert_range=[R*e,(R+1)*e],quant_mode=-1)
            counts=counts.long()
            a,b,_=torch.ops._C_ascend.grouped_matmul_swiglu_quant_weight_nz(
                x=z,weight=w1,group_list=counts.cumsum(0),weight_scale=s1,
                x_scale=sc,bias=None,swiglu_limit=limit)
            y=n.npu_grouped_matmul(x=[a],weight=[w2],scale=[s2],bias=None,per_token_scale=[b],
                split_item=2,group_list_type=1,group_type=0,group_list=counts,output_dtype=BF)[0]
            y=n.npu_moe_token_unpermute(permuted_tokens=y,sorted_indices=row.abs(),probs=weights.to(BF))
            r=torch.empty_like(x)
            dist.reduce_scatter_tensor(r,y)
            h=n.npu_quant_matmul(q,v1,u1,pertoken_scale=s,output_dtype=BF)
            g,u=h.chunk(2,-1)
            g.clamp_(max=limit)
            u.clamp_(-limit,limit)
            h=n.npu_swiglu(h)
            h,hs=n.npu_dynamic_quant(h)
            shared=n.npu_quant_matmul(h,v2,u2,pertoken_scale=hs,output_dtype=BF)
            return shared.add(r,alpha=factor)
        def mc2():
            p0,i0=select(logits,tids)
            aux.wait_stream(main)
            with torch.npu.stream(aux):
                q,s=n.npu_dynamic_quant(x)
                h=n.npu_quant_matmul(q,v1,u1,pertoken_scale=s,output_dtype=BF)
            opts=dict(expert_ids=i0,group_ep=name,ep_world_size=N,ep_rank_id=R,
                      moe_expert_num=E,expert_shard_type=0,shared_expert_rank_num=0,global_bs=0,comm_alg='')
            z,sc,info,counts,rc,_,expand=n.npu_moe_distribute_dispatch_v2(
                x=x,quant_mode=2,expert_token_nums_type=0,**opts)[:7]
            aux.wait_stream(main)
            with torch.npu.stream(aux):
                g,u=h.chunk(2,-1)
                g.clamp_(max=limit)
                u.clamp_(-limit,limit)
                h,hs=n.npu_dynamic_quant(n.npu_swiglu(h))
            a,b,_=torch.ops._C_ascend.grouped_matmul_swiglu_quant_weight_nz(
                x=z,weight=w1,group_list=counts,weight_scale=s1,x_scale=sc,bias=None,swiglu_limit=limit)
            y=n.npu_grouped_matmul(x=[a],weight=[w2],scale=[s2],bias=None,per_token_scale=[b],
                split_item=2,group_list_type=0,group_type=0,group_list=counts,output_dtype=BF)[0]
            aux.wait_stream(main)
            with torch.npu.stream(aux):
                shared=n.npu_quant_matmul(h,v2,u2,pertoken_scale=hs,output_dtype=BF)
            r=n.npu_moe_distribute_combine_v2(expand_x=y,expert_scales=p0,
                ep_send_counts=rc,expand_scales=expand,comm_quant_mode=0,assist_info_for_combine=info,**opts)
            main.wait_stream(aux)
            return shared.add(r,alpha=factor)

        def mega(chunks,overlap):
            # Pack a whole rank's quantized input, scale and routing data into one transfer.
            q,s=n.npu_dynamic_quant(x)
            p0,i0=select(logits,tids)
            pack=torch.cat([q,s.reshape(t,1).view(torch.int8),p0.view(torch.int8),i0.view(torch.int8)],1)
            result=torch.empty_like(x)
            m=t//chunks
            assert m*chunks==t
            def submit(j):
                tx=pack.narrow(0,j*m,m)
                rx=pack.new_empty((2*m,pack.size(1)))
                work=dist.all_gather_into_tensor(rx,tx,group=pair,async_op=overlap)
                return rx,work
            # One lookahead, pair HCCL stream ordered AG0,AG1,RS0,AG2,RS1,...
            pending=submit(0)
            returns=[]
            for j in range(chunks):
                rx,work=pending
                if overlap:
                    work.wait()
                if overlap and j+1<chunks:
                    pending=submit(j+1)
                a,b,c,f=rx.split([H,4,4*K,4*K],1)
                buf.x[:2*m].copy_(a)
                buf.x_sf[:2*m].copy_(b.view(torch.float32).reshape(-1))
                buf.topk_weights[:2*m].copy_(c.view(torch.float32))
                # Negative or out-of-range destinations are ignored by MegaMoE.
                buf.topk_idx[:2*m].copy_(f.view(torch.int32).long()-(R//8)*(E//2))
                part=x.new_empty((2*m,H))
                mm.w8a8_mega_moe(part,*ma,buf,*ms,activation_clamp=limit,routed_scaling_factor=factor)
                rs=dist.reduce_scatter_tensor(result.narrow(0,j*m,m),part,group=pair,async_op=overlap)
                if overlap:
                    returns.append((rs,part,rx))
                elif j+1<chunks:
                    pending=submit(j+1)
            for rs,_,_ in returns:
                rs.wait()
            return result

        ref=baseline()
        torch.npu.synchronize()
        log("REF",t)
        funcs={'ag':baseline,'one':lambda:mega(1,False)}
        if t%2==0:
            funcs.update(serial2=lambda:mega(2,False),pipe2=lambda:mega(2,True))
        if t>=128 and t%4==0:
            funcs.update(serial4=lambda:mega(4,False),pipe4=lambda:mega(4,True))
        if t<=64 and os.getenv('MC2','1')=='1':
            funcs['mc2']=mc2
        def checks(y):
            a,b=y.float().flatten(),ref.float().flatten()
            metrics=ag(torch.stack([(a-b).norm()/b.norm(),F.cosine_similarity(a,b,dim=0)]).view(1,-1))
            return [metrics[:,0].max().item(),metrics[:,1].min().item()]
        graphs={};errors={}
        hist=torch.bincount(ag(idx).cpu().long().flatten(),minlength=E)[R*e:(R+1)*e]
        for key,fn in funcs.items():
            log('BEGIN',key)
            y=fn()
            torch.npu.synchronize()
            err=checks(y)
            log('CHECK',key,t,err)
            assert err[0]<.035 and err[1]>.999
            if key=='one':
                cnt=buf.expert_recv_count.cpu().sum(0)
                assert torch.equal(cnt,hist),(cnt,hist)
            for _ in range(2): fn()
            torch.npu.synchronize()
            dist.barrier()
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=main):
                z=fn()
            z.fill_(float('nan'))
            for _ in range(3): graph.replay()
            torch.npu.synchronize()
            err=checks(z)
            log('REPLAY',key,t,err)
            assert err[0]<.035 and err[1]>.999
            graphs[key]=(graph,z)
            errors[key]=err
        flush=torch.empty(336*1024*1024,dtype=torch.uint8,device='npu')
        sync=torch.zeros(1,device='npu')
        samples={k:[] for k in funcs}
        for block in range(int(os.getenv('BLOCKS','4'))):
            keys=list(funcs)
            if block%2: keys.reverse()
            for key in keys:
                graph,z=graphs[key]
                events=[(torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)) for _ in range(6)]
                for start,end in events:
                    flush.zero_()
                    dist.all_reduce(sync)
                    start.record()
                    graph.replay()
                    end.record()
                torch.npu.synchronize()
                samples[key].extend(start.elapsed_time(end)*1000 for start,end in events[1:])
        timing=ag(torch.tensor(list(samples.values()),device='npu').unsqueeze(0)).cpu()
        assert timing.min().item()>0
        slow=timing.max(dim=0).values
        us={key:round(statistics.median(row.tolist()),3) for key,row in zip(funcs,slow)}
        log('US',t,us)
        if R==0:
            with open('/tmp/'+os.environ['TAG']+'.jsonl','a') as fp:
                print(json.dumps(dict(t=t,us=us,errors=errors,rank_us=timing.tolist())),file=fp)
        # Matched variants should return the same tensor even with independent scheduling.
        for k in (2,4):
            if 'pipe'+str(k) in graphs:
                left=graphs['pipe'+str(k)][1].float()
                right=graphs['serial'+str(k)][1].float()
                diff=ag(((left-right).norm()/right.norm()).reshape(1)).max().item()
                log('PAIR_CHECK',t,k,diff)
                assert diff<0.005
        if t==int(os.getenv('PROFILE','-1')):
            import contextlib
            prof=contextlib.nullcontext()
            if R==0:
                import torch_npu.profiler as pr
                prof=pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],
                    on_trace_ready=pr.tensorboard_trace_handler('/tmp/trace_'+os.environ['TAG']),
                    experimental_config=pr._ExperimentalConfig(profiler_level=pr.ProfilerLevel.Level1))
            dist.barrier()
            with prof:
                dist.barrier()
                for k in ('serial2','pipe2','serial4','pipe4'):
                    for _ in range(3):
                        graphs[k][0].replay()
                    torch.npu.synchronize()
            dist.barrier()
        if os.getenv('RECHECK')=='1':
            # Change both activations and routing in place without recapturing.
            os.environ['SEED']=str(int(os.environ['SEED'])+100)
            alt_x,alt_logits=inputs(t,H,K,gate,bias,norm)
            os.environ['SEED']=str(int(os.environ['SEED'])-100)
            x.copy_(alt_x)
            logits.copy_(alt_logits)
            _,alt_idx=select(logits,tids)
            assert not torch.equal(alt_idx,idx)
            ref=baseline()
            torch.npu.synchronize()
            for key,(graph,z) in graphs.items():
                z.fill_(float('nan'))
                graph.replay()
                torch.npu.synchronize()
                err=checks(z)
                log('CHANGED',key,t,err)
                assert err[0]<.035 and err[1]>.999
            del alt_x,alt_logits,alt_idx
        del graphs,graph,events,flush,z,y
        gc.collect()
    dist.barrier()
    torch.npu.synchronize()
    buf.destroy()
    dist.barrier()

if __name__=='__main__':
    torch.set_num_threads(3)
    torch.npu.set_device(L)
    torch.npu.config.allow_internal_format=True
    dist.init_process_group('hccl')
    assert dist.get_world_size()==N and R%8==L
    dist.barrier()
    log('WORLD',N,torch.__version__,n.__version__)
    for j in range(2):
        g=dist.new_group(list(range(8*j,8*j+8)),backend='hccl')
        if j==R//8: local=g
    for j in range(8):
        g=dist.new_group([j,j+8],backend='hccl')
        if j==L: pair=g
    mc=dist.new_group(list(range(16)),backend='hccl')
    test=torch.tensor([R],device='npu',dtype=torch.int32)
    dist.all_reduce(test,group=pair)
    assert test.item()==2*L+8
    log('PAIRS OK')
    with torch.inference_mode(),torch.npu.stream(torch.npu.Stream()):
        bench('/v41',list(map(int,sys.argv[1:])),local,pair,mc)
    dist.destroy_process_group()
    log('DONE')
