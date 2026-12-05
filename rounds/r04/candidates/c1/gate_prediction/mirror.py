# Design-time mirror of xla/service/gpu/model/gpu_dot_fusion_cost_model.cc (v4) for an A100 40GB.
# Used only to predict which lowering the cost decision would choose on the training shapes.
import math, re, sys
CORES=108; CLK=1.41; BW=1555.2e9; SMEM=167936; SMEM_OPTIN=166912; THR=2048; REGS=65536; MAXB=32
PEAK_F16=4*256*2*CLK*CORES  # flops per ns (matrix unit, cuda_core_info_table.cc:108)
L2BW=6.65e12*(BW/3352.32e9)
TAB=[(8192,0.00043418),(16384,0.00092645),(32768,0.00184066),(65536,0.00359877),(131072,0.00724035),(262144,0.01447766),(524288,0.02830100),(1048576,0.05448203),(2097152,0.10550455),(4194304,0.19454216),(8388608,0.32555948),(16777216,0.48194352),(33554432,0.60084187),(67108864,0.71295513),(134217728,0.79326842),(268435456,0.83355906),(536870912,0.89447866),(1073741824,0.93435348),(2147483648,0.94308240),(4294967296,0.94739100),(8589934592,0.94989600)]
def effbw(n):
    if n<=TAB[0][0]: return TAB[0][1]*BW
    if n>=TAB[-1][0]: return TAB[-1][1]*BW
    for (s1,f1),(s2,f2) in zip(TAB,TAB[1:]):
        if s1<n<=s2: t=(n-s1)/(s2-s1); return (f1+t*(f2-f1))*BW
def cdiv(a,b): return -(-a//b)
TAX=1300.0  # ns
def pipelined(stages,kit,comp,rd,wr):
    if stages<=1 or kit<=1: return rd+wr+comp+kit*TAX
    ic=comp/kit; irm=rd/kit; im=irm+TAX
    it=max(max(irm,ic), max(im,ic)/(stages-1))
    pro=min(stages-1,kit); return pro*im+(kit-pro)*it+pro*ic+wr
def dot_time(b,m,n,k,cfg,es=2):
    tm,tn,tk,st,w=cfg
    tbs=cdiv(b,1)*cdiv(m,tm)*cdiv(n,tn)
    waves=cdiv(tbs,CORES); flops=2*tm*tn*k*waves*CORES
    rate=PEAK_F16*(0.5 if tm<32 else 1.0); comp=flops/rate
    main=(b*m*k+b*k*n)*es; out=b*m*n*es; bw=effbw(main+out)
    rd=main/bw*1e9; wr=out/bw*1e9
    smem=(tm*tk+tn*tk)*es*st
    if smem>SMEM_OPTIN: return None
    thr=w*32; regs=cdiv(tm*tn*32,thr*32)+24
    act=max(1,min(SMEM//smem, THR//thr, REGS//(regs*thr))); act=min(act,MAXB)
    lw=cdiv(tbs,act*CORES); kit=cdiv(k,tk)
    pl=pipelined(st,kit,comp/lw,rd/lw,wr/lw)*lw
    l2=(tm*k*es+tn*k*es)*tbs/L2BW*1e9+kit*400
    return max(pl,l2)
CFGS=[tuple(int(x) for x in re.search(r'block_m: (\d+) block_n: (\d+) block_k: (\d+) num_stages: (\d+) num_warps: (\d+)',l).groups()) for l in open(sys.argv[1]) if l.startswith('config')]
def best(b,m,n,k): return min(t for t in (dot_time(b,m,n,k,c) for c in CFGS) if t is not None)
def mem(nbytes): return nbytes/effbw(nbytes)*1e9
def forms(N,K,Ms):
    G=len(Ms); S=sum(Ms); mx=max(Ms)
    per=sum(best(1,mi,N,K) for mi in Ms)+mem(2*S*N*2)            # G dots + concatenate copy
    inm=mem(S*K*2+G*S*K*2)+best(1,S,N,G*K)                       # ragged expansion: mask lhs to [G,S,K], one GEMM over G*K
    outm=best(1,S,G*N,K)+mem(G*S*N*2+S*N*2)                      # every row x every group, then select its group (NaN-safe)
    bat=mem(S*K*2+G*mx*K*2)+best(G,mx,N,K)+mem(G*mx*N*2+S*N*2)   # zero-pad groups to max rows, batched GEMM, gather rows
    return per,inm,outm,bat
print("shape                         per-group  ragged-in  out-mask  batched   (model us at 1.41 GHz)  ratios per/x")
for name,N,K,Ms in [("1928x728 G6",1928,728,[249,60,556,52,11,3]),("2120x1000",2120,1000,[1,5,1,25]),("528x2000",528,2000,[1,2,8,36]),("752x400",752,400,[2,459])]:
    p,i,o,b=forms(N,K,Ms)
    print(f"{name:28s} {p/1e3:9.1f} {i/1e3:9.1f} {o/1e3:9.1f} {b/1e3:9.1f}    {p/i:5.2f} {p/o:5.2f} {p/b:5.2f}")
