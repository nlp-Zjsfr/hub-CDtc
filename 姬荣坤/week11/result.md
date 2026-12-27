# 结果
使用deepseek对week11的课件进行了RAG知识库的建立，使用BM25和Biencoder的混合排序（top10）,然后把这个流程做成了skill。
做成skill后，对week10的课件内容也建立了RAG知识库，调用skill后花费仅0.25元，且使用deespeek进行问答真实采用了ppt的内容。
![alt text](image.png)
查看dsh轨迹使用了该skill
![alt text](image-1.png)
