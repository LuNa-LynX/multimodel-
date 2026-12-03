from pydantic import BaseModel,Field
class TextRequest(BaseModel):
    text:str=Field(min_length=1,max_length=20000)
class RetrievalRequest(BaseModel):
    query:str=Field(min_length=1,max_length=500)
    top_k:int=Field(default=6,ge=1,le=20)
