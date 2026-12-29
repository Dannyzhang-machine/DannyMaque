from pathlib import Path
import hashlib,json
import numpy as np
HOME=Path(__file__).resolve().parent
LOCAL=HOME.parents[1]/'docs/reports/20261217-additivity'
OUT=LOCAL if LOCAL.is_dir() else HOME
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(name,data):
    def conv(a):
        if isinstance(a,(np.ndarray,np.generic)):return a.tolist()
        raise TypeError(str(type(a)))
    with (OUT/name).open('w',encoding='utf-8',newline='\n') as f:
        f.write(json.dumps(data,indent=1,default=conv,allow_nan=False,ensure_ascii=False)+'\n')
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
