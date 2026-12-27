\# Document Q\&A with Citations



Upload PDFs and ask questions. Answers come from the documents and cite the file

and page. The app says "I don't know" when the evidence is missing.



\*\*Live demo:\*\* https://document-app-citationsgit-2rgn3rys63itqdrscto79x.streamlit.app/



\*\*Stack:\*\* Python, Streamlit, LangChain, Chroma, PyMuPDF, bge-small embeddings,

gpt-oss-20b on Groq



\## How it works

1\. Extract text from each PDF page, keeping file name and page number

2\. Split into overlapping 100-token chunks, which may cross pages

3\. Embed the chunks and retrieve the top 8

4\. Refuse if the best score is below 0.45, otherwise answer with citations



It also rewrites follow-up questions and shows the closest source sentence for

each citation.



\## Chunk size comparison

First version (4 chunks, split page by page), 20 questions, 6-page test handbook:



| Metric | 100 tokens | 400 tokens |

|---|---|---|

| Hit rate@1 | 94% | 82% |

| Hit rate@4 | 100% | 94% |

| Correct answers | 90% | 90% |

| Faithfulness (LLM-judged) | 100% | 100% |

| Answer relevance (LLM-judged) | 100% | 100% |

| Median latency | 1.05s | 1.29s |

| Cost per query (paid rate) | $0.000111 | $0.000212 |



\## Real-document test

Current version on the NIST AI Risk Management Framework (48 pages):



\- Tuning set: 13/15 correct, faithfulness 91%, median latency 1.20s

\- 15 new questions: 13/15 correct (graded by an AI assistant)



\## Limitations

\- Small test sets

\- It can wrongly say "I don't know", or give a vague answer

\- Words split across PDF lines can be missed by search

\- Scanned PDFs are not supported

\- Retrieved text is sent to Groq



\## Run it

&#x20;   pip install -r requirements.txt

&#x20;   # add GROQ\_API\_KEY=your-key to a .env file

&#x20;   streamlit run app.py

