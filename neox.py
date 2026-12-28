"""Minimal GPT-NeoX forward pass (float32), loading public Pythia .bin files with weights_only=True."""
import torch,os,math
import torch.nn.functional as F
CK=os.path.join(os.path.dirname(os.path.abspath(__file__)),"downloads","ck")
CFG={"70m":(6,512,8),"160m":(12,768,12)}
def load(size,step,dev):
    sd=torch.load(f"{CK}/{size}_{step}.bin",map_location="cpu",weights_only=True)
    return {k:v.float().to(dev) for k,v in sd.items() if v.is_floating_point() and not k.endswith(("masked_bias","inv_freq")) and v.ndim<=2}
def rot(x,cos,sin):
    a,b=x.chunk(2,-1); return x*cos+torch.cat((-b,a),-1)*sin
def hidden(p,size,x):
    L,D,H=CFG[size]; d=D//H; r=d//4; B,T=x.shape; dev=x.device
    f=1/(10000**(torch.arange(0,r,2,device=dev).float()/r)); t=torch.arange(T,device=dev).float()[:,None]*f[None]
    e=torch.cat((t,t),-1); cos,sin=e.cos(),e.sin()
    h=F.embedding(x,p["gpt_neox.embed_in.weight"])
    for i in range(L):
        g=lambda n:p[f"gpt_neox.layers.{i}.{n}"]
        ln=lambda y,n:F.layer_norm(y,(D,),g(n+".weight"),g(n+".bias"),1e-5)
        q,k,v=F.linear(ln(h,"input_layernorm"),g("attention.query_key_value.weight"),g("attention.query_key_value.bias")).view(B,T,H,3*d).transpose(1,2).chunk(3,-1)
        q=torch.cat((rot(q[...,:r],cos,sin),q[...,r:]),-1); k=torch.cat((rot(k[...,:r],cos,sin),k[...,r:]),-1)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,T,D)
        a=F.linear(a,g("attention.dense.weight"),g("attention.dense.bias"))
        m=F.linear(F.gelu(F.linear(ln(h,"post_attention_layernorm"),g("mlp.dense_h_to_4h.weight"),g("mlp.dense_h_to_4h.bias"))),g("mlp.dense_4h_to_h.weight"),g("mlp.dense_4h_to_h.bias"))
        h=h+a+m
    return F.layer_norm(h,(D,),p["gpt_neox.final_layer_norm.weight"],p["gpt_neox.final_layer_norm.bias"],1e-5)
def tokloss(p,size,x,keep=None,chunk=2048):
    """x: B x (T+1) token ids -> losses in nats, B x T (or the last `keep` positions). Logits are made in chunks to save memory."""
    x=x.long(); h=hidden(p,size,x[:,:-1]); y=x[:,1:]
    if keep: h=h[:,-keep:]; y=y[:,-keep:]
    B,T=y.shape; h=h.reshape(B*T,-1); y=y.reshape(-1); W=p["embed_out.weight"]
    return torch.cat([F.cross_entropy(h[i:i+chunk]@W.T,y[i:i+chunk],reduction="none") for i in range(0,B*T,chunk)]).view(B,T)
