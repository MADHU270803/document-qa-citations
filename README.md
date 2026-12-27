\# Document Q\&A with Citations



A small app where you upload PDFs and ask questions about them. Each answer

shows the file and page it came from. If the answer isn't in your files, it

should say "I don't know".



Try it: https://document-app-citationsgit-2rgn3rys63itqdrscto79x.streamlit.app/



I built it with Python and Streamlit. PyMuPDF reads the PDFs, LangChain splits

the text, Chroma stores the embeddings (bge-small), and gpt-oss-20b on Groq

writes the answers.



\## How it works



The PDF text is read page by page and cut into small overlapping pieces. When

you ask something, the app picks the 4 closest pieces and sends them to the

model. If even the best one scores below 0.45, it doesn't call the model at all.



\## What I tested



I used 20 questions on a 6-page made-up handbook. Three of them have no answer

in it.



| | 100 tokens | 200 tokens | 400 tokens |

|---|---|---|---|

| Right page ranked first | 94% | 82% | 82% |

| Right page in top 4 | 100% | 94% | 94% |

| Correct answers | 90% | 90% | 90% |

| Time per question (median) | 1.05s | 1.53s | 1.29s |



I kept 100 tokens because it found the right page more often. The 200 run used

an older cut-off (0.55), so compare it with care.



My first cut-off of 0.55 was too strict: it refused "Where is the head office?"

even though the right page was found. Lowering it to 0.45 fixed that.



\## What it can't do yet



\- Read scanned PDFs

\- Remember earlier questions in the chat

\- Promise a correct answer. The test is small, and I tuned the cut-off on it



\## Run it yourself



&#x20;   pip install -r requirements.txt

&#x20;   streamlit run app.py



You need a `.env` file with `GROQ\_API\_KEY=your-key`.

