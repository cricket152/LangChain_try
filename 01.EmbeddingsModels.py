from langchain_community.embeddings import DashScopeEmbeddings

embed=DashScopeEmbeddings()

print(embed.embed_query("我喜欢你！"))
print(embed.embed_documents(["我喜欢你！","你喜欢我吗？","你喜欢我！"])) 