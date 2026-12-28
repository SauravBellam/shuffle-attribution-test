"""Range-download training steps [a,b) of the deduped preshuffled Pile as the batch viewer reads them."""
import subprocess,sys,os
B="https://huggingface.co/datasets/EleutherAI/pile-deduped-pythia-preshuffled/resolve/main/document-%05d-of-00020.bin"
S=1024*2049*2; SH=30_000_000_000
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"downloads","data")
for r in sys.argv[1:]:
    a,b=map(int,r.split("-")); f=f"{out}/steps_{a}_{b}.bin"
    if os.path.exists(f) and os.path.getsize(f)==(b-a)*S: continue
    lo,hi=a*S,b*S; open(f,"wb").close()
    while lo<hi:
        s=lo//SH; e=min(hi,(s+1)*SH)
        with open(f,"ab") as h: subprocess.run(["curl","-sSfL","--retry","3","-r",f"{lo-s*SH}-{e-s*SH-1}",B%s],stdout=h,check=True)
        lo=e
    print(r,os.path.getsize(f)==(b-a)*S,os.path.getsize(f)/1e6,"MB",flush=True)
