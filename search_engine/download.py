"""Download and extract the four expected BEIR files, never arbitrary zip paths."""
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL="https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
FILES=("corpus.jsonl","queries.jsonl","qrels/train.tsv","qrels/test.tsv")

def download(destination="data/external/scifact"):
    with urlopen(URL,timeout=90) as response:
        raw=response.read(20_000_001)
    if len(raw)>20_000_000:
        raise ValueError("unexpected archive size")
    target=Path(destination)
    with ZipFile(io.BytesIO(raw)) as archive:
        for file in FILES:
            item=archive.getinfo("scifact/"+file)
            if item.file_size>50_000_000:
                raise ValueError("unexpected file size")
            path=target/file
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(archive.read(item))
    print("archive SHA-256:",hashlib.sha256(raw).hexdigest())
if __name__=="__main__": download()
