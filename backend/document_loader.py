from pathlib import Path
from typing import List,Any
from langchain_community.document_loaders import TextLoader

def load_all_doc (data_dir : str)-> List[Any]:
    """Load all documents from directory
    """

    data_path=Path(data_dir).resolve()

    documents=[]

    print(f"Path of document {data_path}")

#listing_txt_files

    txt_files=list(data_path.glob("**/*.txt"))

    print(f"Found {len(txt_files)} from {[str(f) for f in txt_files]}")

    for txt_file in txt_files:

        print(f"Loading {txt_file}")

        try:

            loader=TextLoader(str(txt_file))

            loaded=loader.load()

            documents.extend(loaded)

        except Exception as e:
            
            print(f"Error Loading {txt_file} : {e}")

    return documents
        


if __name__== "__main__" :

    docs=load_all_doc('data')
    print(f"The total docs are{len(docs)}")
    print(f"Example content {docs[0] if docs else None}")
