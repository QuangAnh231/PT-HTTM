from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier,NearestCentroid
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
import numpy as np,json
X,y=load_digits(return_X_y=True)
a,b,c,d=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
print(len(a),len(b),np.bincount(y),np.unique(X,axis=0).shape)
for m in [NearestCentroid(),KNeighborsClassifier(3)]:
 p=m.fit(a,c).predict(b)
 print(sum(p==d),accuracy_score(d,p),f1_score(d,p,average='macro'))
M=confusion_matrix(d,p)
print(M)
print([(int(i),int(d[i]),int(p[i])) for i in np.where(p!=d)[0]])
open('data.js','w').write('const [X,Y,T,L]='+json.dumps([v.astype(int).tolist() for v in [a,c,b,d]]))
np.savetxt('matrix.csv',M,fmt='%d',delimiter=',')
