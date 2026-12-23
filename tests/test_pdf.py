from src.data_loader import DataLoader
from pathlib import Path
base_dir=Path(__file__).resolve().parent.parent
data_path=base_dir/"data"/"raw"/"manuals"
dataloader_object=DataLoader(data_path)
documents=dataloader_object.load_document()
print("Total pages:",len(documents))
for i, document in enumerate(documents):
    print("page",i+1)
    print("metadata")
    print(document.metadata)
    print("page_content")
    print(document.page_content)
    print("content length:",len(document.page_content))