\# Document Q\&A with Citations



\*\*Live demo:\*\* https://document-app-citationsgit-2rgn3rys63itqdrscto79x.streamlit.app/



Upload PDFs and ask questions. Answers come from the documents, cite the file

and page, and the app says "I don't know" when the evidence is missing.



\*\*Stack:\*\* Python, Streamlit, LangChain, Chroma, PyMuPDF, bge-small embeddings,

gpt-oss-20b on Groq



\## How it works

1\. Extract text page by page, keeping file name and page number

2\. Split into overlapping chunks and embed them

3\. Retrieve the top 4 chunks

4\. Refuse if the best score is below 0.45, otherwise answer with citations



\## Results

20 questions (3 unanswerable) on a 6-page test handbook:



| Metric | 100 tokens | 400 tokens |

|---|---|---|

| Hit rate@1 | 94% | 82% |

| Hit rate@4 | 100% | 94% |

| Correct answers | 90% | 90% |

| Faithfulness (LLM-judged) | 100% | 100% |

| Answer relevance (LLM-judged) | 100% | 100% |

| Median latency | 1.05s | 1.29s |

| Average cost per query (paid rate) | $0.000111 | $0.000212 |



200 tokens was also tested (with an earlier 0.55 cut-off): hit rate@1 82%, hit rate@4 94%, correct 90%.



\## Limitations

\- The test set is small, and the cut-off was tuned on it

\- Scanned PDFs are not supported



\## Run it

&#x20;   pip install -r requirements.txt

&#x20;   # add GROQ\_API\_KEY=your-key to a .env file

&#x20;   streamlit run app.py

