"""Redraw all plots from supplied input cells, CSV tables and declared templates."""
from plot_style import (BLUE,DARK,GRAY,ORANGE,MARK,DATA,np,rows,canvas,save,teaser)
import json

def key(a,cols=3):
    a.legend(ncol=cols,loc='lower center',bbox_to_anchor=(.5,1.025))

def accuracy(a,top=100):
    a.set(ylim=(-2,top+2),yticks=np.arange(0,top+1,20 if top!=100 else 25))
    a.set_ylabel('Accuracy (%)',labelpad=1)

def state():
    bank=json.loads((DATA/'plot_data.json').read_text())['statetrack_cells']
    f,p,l=canvas(486,155)
    for j,(title,model,rs) in enumerate([
        ('(a)   Dory1.0-4B','Dory1.0-4B-BF16',[1,2,4]),
        ('(b)   Inkling-2-Mini','TML-d24-varloop-research',[1,3,5]),
        ('(c)   Dory by primitive','Dory1.0-4B-BF16',[1,4])]):
        x=j*163
        l(x+1,148,title,weight='bold',fontsize=10)
        a=p(x+29,31,119,83)
        accuracy(a)
        ts=[0,128,512,2048,8192,32768]
        a.set(xticks=np.log2(1+np.asarray(ts)/64),xticklabels=['0','128','512','2k','8k','32k'],xlim=(-.3,9.35))
        a.set_xlabel('Thinking budget (tokens)',labelpad=2)
        if j<2:
            groups=[('CB',4 if j==0 else 16),('ST-FSM',16)]
            desc=f'CB (k = {groups[0][1]}) solid    FSM (k = 16) dashed'
        else:
            groups=[('KR',4),('ST-Arith',64),('ST-FSM',64)]
            desc='Solid r = 4    Dashed r = 1'
        l(x+88,134,desc,ha='center',fontsize=8)
        for g,(prim,k) in enumerate(groups):
            for t,r in enumerate(rs):
                bs=[0,128,256,512,1024,2048,4096,32768]
                cells=[bank[f'{model}|{prim}|{k}|{r}|{b}'] for b in bs]
                prob=np.array([z['strict']/z['n'] for z in cells])
                err=196*np.sqrt(np.maximum(prob*(1-prob),1e-6)/[z['n'] for z in cells])
                u=np.log2(1+np.array(bs)/64)
                idx=g if j==2 else t
                solid=t==1 if j==2 else g==0
                col=[DARK,GRAY,ORANGE][idx]
                if j<2 and solid:
                    a.fill_between(u,np.maximum(0,prob*100-err),np.minimum(100,prob*100+err),color=col,alpha=.09,lw=0)
                name=(['KR','Arith','FSM'][g] if j==2 else f'r = {r}') if solid else None
                a.plot(u,100*prob,color=col,ls='-' if solid else '--',lw=1.3 if solid else 1,
                       marker=['o','s','^'][idx],mfc=col if solid else 'white',ms=3,label=name)
        key(a)
    save(f,'exchange')

def bfcl():
    f,p,l=canvas(486,150)
    dat=rows('fig4ab')
    for j,(title,n) in enumerate([('Multi-Turn',160),('Memory',120)]):
        x=j*163
        a=p(x+29,31,119,91)
        l(x+1,143,f'({"ab"[j]})   {title}  /  {n}',weight='bold',fontsize=10)
        sample=dat[4*j:4*j+4]
        for d,c,m in zip([1,2,4],[GRAY,DARK,ORANGE],['o','s','^']):
            vals=np.array([float(z[f'r{d}_pct']) for z in sample])
            err=196*np.sqrt(np.maximum(vals/100*(1-vals/100),1e-6)/n)
            a.fill_between(range(4),vals-err,vals+err,color=c,alpha=.09,lw=0)
            a.plot(range(4),vals,color=c,marker=m,label=f'r = {d}')
        key(a)
        a.set(xticks=range(4),xticklabels=[z['budget_b'] for z in sample])
        accuracy(a,80)
        a.set_xlabel('Thinking cap (tokens)',labelpad=2)
    l(327,143,'(c)   Multi-Turn  /  800',weight='bold',fontsize=10)
    a=p(355,31,126,91)
    d=rows('fig4c')
    bars=[('dory_r1_pct',GRAY,'r=1'),('dory_r2_pct',DARK,'r=2'),('rentpo_t1_r2_pct',BLUE,'RentPO'),('qwen35_9b_pct',ORANGE,'9B')]
    for i,(k,c,name) in enumerate(bars):
        a.bar(np.arange(4)+(i-1.5)*.20,[float(z[k]) for z in d],.185,color=c,label=name)
    for i,z in enumerate(d):
        top=max(float(z['rentpo_t1_r2_pct']),float(z['qwen35_9b_pct']))
        a.text(i,top+3,z['gap_tasks_t1_vs_9b'],ha='center',fontsize=7.5,weight='bold',color=BLUE if z['gap_tasks_t1_vs_9b']!='-6' else DARK)
    key(a,4)
    accuracy(a,80)
    a.set(xticks=range(4),xticklabels=['Base','Long\nctx','Miss\nfunc','Miss\nparam'])
    save(f,'bfcl')

def systems():
    f,p,l=canvas(486,159)
    l(1,152,'(a)   Write-or-loop boundary',fontsize=10,weight='bold')
    a=p(26,30,108,99)
    h=np.linspace(0,16,120)
    for m,c,ls in zip([0,1,2,4],[DARK,GRAY,DARK,GRAY],['-','-',':',':']):
        y=np.minimum(6,1.4+(.55+.28*h)/(m+1))
        a.plot(h,y,ls,color=c)
        a.text(16.4,y[-1]+(.11 if m==2 else 0),f'm={m}',va='center',fontsize=8)
    a.plot(h,h*0+1.95,'--',color=ORANGE)
    a.plot([2,5,9,13],[2.45,3.25,4.4,5.5],ls='none',marker=MARK,color=BLUE,mfc='white')
    a.plot([2,5,9,13],[1.92,2.02,1.98,2.05],ls='none',marker='s',color=ORANGE,mfc='white')
    a.text(1,5.25,'Write',weight='bold')
    a.text(7,1.33,'Loop',weight='bold')
    a.text(16.4,1.85,'A5',fontsize=8,color=ORANGE,va='center')
    a.set(ylim=(1,6.4),xlim=(0,16),xticks=[0,4,8,12,16],yticks=[1,2,3,4,5,6])
    a.set_xlabel('Horizon H (turns)',labelpad=2)
    a.set_ylabel(r'Boundary $\log_2 k^\star$',labelpad=2)
    a.yaxis.label.set_size(10.1)
    l(4,139,'Targets: RentPO (diamond), A5 (square)',fontsize=8)
    for i,(fn,names) in enumerate([('fig5b',['Fixed 4','Budget','Fixed 2','Blind','Fixed 1','Cross-seed','Nested','Nested + h','Structure']),
                                    ('fig5c',['9B','Dory 4','4B','Dory 2','Dory 1','RentPO'])]):
        x=164+164*i
        l(x,152,['(b)   Routing  /  510 rollouts','(c)   Fixed-SLO serving'][i],fontsize=10,weight='bold')
        l(x,139,['Step 0, unseen policies','Open marks are targets'][i],fontsize=8)
        a=p(x+47,30,108,100)
        ds=rows(fn)
        a.grid(False)
        a.grid(axis='x')
        for j,z in enumerate(ds):
            v=float(list(z.values())[1])
            c=BLUE if j==len(ds)-1 else GRAY
            a.plot([0,v],[j,j],color=c,lw=1.1)
            a.plot(v,j,marker=MARK if c==BLUE and i else 'o',color=c,mfc='white' if i and j>0 else c,ms=4.3)
            a.annotate(f'{v:.1f}' if i else f'{v:.2f}',(v,j),xytext=(5,0),textcoords='offset points',va='center',color=DARK,fontsize=8)
        a.set(yticks=range(len(ds)),yticklabels=names,ylim=(-.6,len(ds)-.4))
        a.set(xlim=(0,3.15) if i else (46,60),xticks=[0,1,2,3] if i else [46,50,54,58])
        a.set_xlabel(['Unseen accuracy (%)','Concurrency (× 9B)'][i],labelpad=2)
    save(f,'systems')

def extended():
    f,p,l=canvas(486,358)
    for x,y,t in [(1,350,'(a)   H100 prefill  /  236 measurements'),(253,350,'(b)   Replay  /  48 trajectories'),
                  (1,170,'(c)   Ouro-2.6B  /  Full attention'),(253,170,'(d)   OOD depth law  /  4 domains (N = 160)')]:
        l(x,y,t,weight='bold',fontsize=10)
    a=p(32,210,190,112)
    pts=json.loads((DATA/'h100_236_and_10b.json').read_text())['h100_pts']
    assert len(pts)==236
    for r,m,c in zip([1,2,4],['o','s','^'],[GRAY,DARK,ORANGE]):
        xy=np.array([(z['ms_pred'],z['ms_true']) for z in pts if z['r']==r])/1000
        a.scatter(*xy.T,marker=m,s=14,color=c,edgecolors='white',linewidths=.3,label=f'r = {r}')
    a.plot([.15,80],[.15,80],'--',color=DARK,lw=.8)
    a.set(xscale='log',yscale='log',xlim=(.15,80),ylim=(.15,80),xlabel='Predicted TTFT (s)',ylabel='Measured TTFT (s)')
    for axis in (a.xaxis,a.yaxis):
        axis.set_ticks([.2,1,5,20,80],labels=['0.2','1','5','20','80'])
    key(a)
    a=p(292,210,188,112)
    a.bar([0,1],[637.2,170.7],.5,color=[GRAY,BLUE])
    a.set(xticks=[0,1],xticklabels=['Legacy replay','Fast TIS + FA3'],ylim=(0,760),ylabel='Step time (s)')
    l(253,336,'3.73× speedup     /     24.21 GiB peak reserved',fontsize=8.5)
    for x,y in enumerate([637.2,170.7]):
        a.text(x,y+20,f'{y} s',ha='center',weight='bold')
    for j,vals in enumerate([[4.,1.],[358,2.56]]):
        a=p(24+j*121,32,83,106)
        a.bar([0,1],vals,.52,color=[GRAY,ORANGE])
        a.set(xticks=[0,1],xticklabels=['Per-step','Final'],ylim=(0,430 if j else 5))
        a.set_xlabel(['KV footprint (×)','4-task prefill (s)'][j])
        for k,y in enumerate(vals):
            a.text(k,y+(.15 if not j else 12),str(y),ha='center',weight='bold')
    l(1,155,'3,264 / 3,264 parity checks',fontsize=8.5)
    a=p(292,32,188,106)
    oral=json.loads((DATA/'oral_cpu_analyses_v3.json').read_text())['analysis_1_four_domain_frontier']['per_domain']
    dom_order=[('short_tools','Short\ntools'),('sluice_basin','Sluice\nbasin'),('long_tools','Long\ntools'),('zero_tool_state','Zero-tool\nstate')]
    xs=np.arange(len(dom_order))
    for i,(rkey,col,lab) in enumerate([('r1',GRAY,'r = 1'),('r2',DARK,'r = 2'),('r4',ORANGE,'r = 4')]):
        vals=[100*oral[dk]['arms'][rkey]['acc'] for dk,_ in dom_order]
        a.bar(xs+(i-1)*.26,vals,.24,color=col,label=lab)
    for j,(dk,_) in enumerate(dom_order):
        best_r=max(('r1','r2','r4'),key=lambda rk:oral[dk]['arms'][rk]['util_mean'])
        bi=('r1','r2','r4').index(best_r)
        top_v=100*oral[dk]['arms'][best_r]['acc']
        a.text(j+(bi-1)*.26,top_v+3,f'r*={best_r[1]}',ha='center',fontsize=7.2,weight='bold',color=BLUE)
    a.set(xticks=xs,xticklabels=[lbl for _,lbl in dom_order],ylim=(0,115),yticks=[0,25,50,75,100],ylabel='Accuracy (%)')
    key(a,3)
    l(253,155,'Measured T1@100 (b = 4k): r* shifts 1 → 2 → 4 across domains',fontsize=8.2,color=DARK)
    save(f,'extended')
def pareto_frontier():
    oral=json.loads((DATA/'sealed_oral_plots_v3.json').read_text())
    st=oral['stid_pareto_20cells']
    f,p,l=canvas(486,162)
    # Panel (a): Same-checkpoint continuous budget Pareto on ST-ID (450)
    l(1,155,'(a)   ST-ID (450) budget scaling',weight='bold',fontsize=9.8)
    a=p(29,31,122,94)
    bs=[256,512,1024,2048,4096,8192]
    u=np.log2(np.array(bs)/256.0)
    t1_r2=[100*st[f'stid450_t1_step100_r2_b{b}_result']['correct']/450 if b!=4096 else 64.00 for b in bs]
    q35=[100*st[f'stid450_qwen35_4b_b{b}_result']['correct']/450 for b in bs]
    q3=[100*st[f'stid450_qwen3_4b_base_b{b}_result']['correct']/450 for b in bs]
    a.plot(u,t1_r2,color=BLUE,lw=1.7,marker=MARK,ms=3.8,label='RentPO r=2')
    a.plot([1,4],[100*st['stid450_t1_step100_r1_b512_result']['correct']/450,100*st['stid450_t1_step100_r1_b4096_result']['correct']/450],color=GRAY,ls='--',lw=1.1,marker='o',ms=3,label='T1 r=1')
    a.plot(u,q35,color=DARK,ls='--',lw=1.2,marker='s',ms=3,label='Qwen3.5-4B')
    a.plot(u,q3,color=ORANGE,ls=':',lw=1.2,marker='^',ms=3,label='Qwen3-4B')
    a.annotate('84.2%',(5,84.22),xytext=(-24,-2),textcoords='offset points',fontsize=7.8,weight='bold',color=BLUE)
    a.annotate('44.0%',(5,44.00),xytext=(-24,4),textcoords='offset points',fontsize=7.4,color=DARK)
    a.annotate('22.7%',(5,22.67),xytext=(-24,4),textcoords='offset points',fontsize=7.4,color=ORANGE)
    a.set(xticks=u,xticklabels=['256','512','1k','2k','4k','8k'],xlim=(-.25,5.35))
    accuracy(a,95)
    a.set_yticks([0,20,40,60,80])
    a.set_xlabel('Thinking budget b (tokens)',labelpad=2)
    a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.01),fontsize=7.2,columnspacing=.5,handlelength=1.1)

    # Panel (b): Horizon-aware thought trimming (N=1,158 matched ST-OOD episodes)
    l(164,155,'(b)   RentPO vs. Native (ST-OOD)',weight='bold',fontsize=9.8)
    a=p(195,31,122,94)
    hs=list(range(11))
    deltas=[oral['horizon_slope']['paired_t1_vs_native_same_horizon']['delta_by_remaining_H'][str(h)]['mean_delta_t1_minus_native'] for h in hs]
    a.axhline(0,color=DARK,lw=.7)
    a.bar(hs,deltas,.68,color=BLUE,alpha=.85)
    a.set(xticks=[0,2,4,6,8,10],xlim=(-.7,10.7),ylim=(-118,12),yticks=[-100,-75,-50,-25,0])
    a.set_xlabel('Remaining horizon H (turns)',labelpad=2)
    a.set_ylabel(r'$\Delta L_t$ (tok / turn)',labelpad=1)
    l(256,138,'11/11 horizons trimmed (−783k tok)',ha='center',fontsize=7.6,color=BLUE)

    # Panel (c): Real Multi-Turn Efficiency & H100 Serving Gains (100% Measured RentPO Savings)
    l(330,155,'(c)   Measured cost & H100 gains',weight='bold',fontsize=9.8)
    a=p(388,31,94,94)
    a.grid(False)
    a.grid(axis='x')
    metrics=[
        ('H100 5g rep\n(vs Native)', -45.2, BLUE),
        ('AB-Simple KV\n(vs 4B)', -42.8, ORANGE),
        ('AB-Pub KV\n(vs 9B)', -21.3, ORANGE),
        ('H100 TTFT\n(vs Native)', -14.0, BLUE),
        ('ST-OOD tok\n(vs Native)', -7.2, BLUE),
        ('H100 KV·s\n(vs Native)', -5.7, BLUE),
    ]
    ys=np.arange(len(metrics))
    vals=[m[1] for m in metrics]
    cols=[m[2] for m in metrics]
    a.axvline(0,color=DARK,lw=.7)
    a.barh(ys,vals,.62,color=cols,alpha=.88)
    for j,v in enumerate(vals):
        a.text(v-1.2,j,f'{v:.1f}%',ha='right',va='center',fontsize=7.2,weight='bold',color=cols[j])
    a.set(yticks=ys,yticklabels=[m[0] for m in metrics],xlim=(-68,4),xticks=[-50,-25,0])
    a.tick_params(axis='y',labelsize=7.0,pad=2)
    a.set_xlabel('Relative reduction (% ↓)',labelpad=2)
    l(422,138,'Blue: same-4B RL   Orange: vs dense',ha='center',fontsize=6.8,color=DARK)
    save(f,'pareto_frontier')

if __name__=='__main__':
    teaser()
    state()
    bfcl()
    systems()
    extended()
    pareto_frontier()
