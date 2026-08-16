"""向量化封装,调用OpenAI Embeddings"""
from typing import Iterable

from openai import OpenAI


class Embedder:
    """OpenAI Embedder同步封装"""

    def __init__(
            self,
            api_key:str,
            base_url:str,
            model:str = "text-embedding-3-small",
            batch_size:int = 10,
    ):
        self._client = OpenAI(api_key=api_key,base_url=base_url)
        self._model = model
        self.batch_size = batch_size

    @property
    def model(self) -> str:
        return self._model

    def encode(self,texts:Iterable[str]) -> list[list[float]] :
        """批量编码"""
        texts=list(texts)
        if not texts:
            return []
        out:list[list[float]] = []
        for i in range(0,len(texts),self.batch_size):
            batch = texts[i:i+self.batch_size]
            resp = self._client.embeddings.create(model=self.model,input=batch)
            out.extend(item.embedding for item in resp.data)
        return out

    def encode_one(self,text:str) -> list[float] :
        return self.encode([text])[0]

