import re,xml.etree.ElementTree as E, numpy as np, json,hashlib
from pathlib import Path
from scipy.special import rel_entr
import sys
path=Path(sys.argv[1]); root=E.parse(path).getroot()
expected_counts=np.array([268,116,380,75,63,194,43,1,3,25,46,16,2,9,3,1,7,1])
ann=[.036,.015,.031,.028]
results=[]
for g in root.iter():
 id=g.get('id','')
 if not id.startswith('axes_'): continue
 color_bars={'#4c72b0':[],'#dd8452':[]}
 for child in g:
  if not child.get('id','').startswith('patch_'): continue
  node=list(child)[0]
  if not node.tag.endswith('path'): continue
  s=node.get('style',''); c=re.search(r'fill:(#[0-9a-f]+)',s)
  if not c or c[1] not in color_bars: continue
  d=node.get('d')
  base=float(re.search(r'[Mm]\s+[-0-9.]+,([-0-9.]+)',d)[1])
  v=re.search(r'([Vv])\s+([-0-9.]+)',d)
  h=0. if not v else (base-float(v[2]) if v[1]=='V' else -float(v[2]))
  assert h>=0
  color_bars[c[1]].append(h)
 p,q=[np.asarray(x,dtype=float) for x in color_bars.values()]
 assert len(p)==18 and len(q)==18
 p/=p.sum(); q/=q.sum()
 assert np.array_equal(np.rint(p*1253).astype(int),expected_counts)
 m=.5*(p+q)
 js=.5*sum(rel_entr(p,m)+rel_entr(q,m))
 pp=(p+1e-9)/(p+1e-9).sum(); qq=(q+1e-9)/(q+1e-9).sum(); mm=.5*(pp+qq)
 smoothed=.5*sum(rel_entr(pp,mm)+rel_entr(qq,mm))
 candidates=[]
 for n in range(1,2049):
  cnt=np.rint(q*n).astype(int)
  if np.max(np.abs(q*n-cnt))<.00015 and cnt.sum()==n:
   candidates.append(dict(n_valid=n,retention_if_2048=n/2048,counts=cnt.tolist(),max_absolute_count_error=float(np.max(np.abs(q*n-cnt)))))
 i=len(results)
 results.append(dict(seed_label=20+i,axes_id=id,annotation_js=ann[i],svg_js=float(js),svg_js_eps_1e9=float(smoothed),empirical_height=color_bars['#4c72b0'],model_height=color_bars['#dd8452'],empirical_pmf=p.tolist(),model_pmf_conditional=q.tolist(),empirical_counts=expected_counts.tolist(),integer_denominator_candidates=candidates))
result=dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),method='SVG direct child path rectangles within axes groups by empirical blue and learned orange fill, using absolute M/m initial y and V/v vertical coordinates; normalize positive heights to sum1. All blue PMFs matched exact NOAA counts (1253). Natural-log JS from scipy.special.rel_entr, with and without historical eps smoothing. Denominator candidate search is conditional on 2048 total shots, scanning n=1..2048 for max count reconstruction error <0.00015 and integer sum n; SVG precision tolerance, not raw shot log. No original SVG distributed.',panels=results)
print(json.dumps(result,indent=2))