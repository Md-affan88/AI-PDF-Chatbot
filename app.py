
import streamlit as st
import os

from io import BytesIO
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# =================================
# 1. Page Configuration
# =================================

st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI PDF Chatbot")
st.write("Upload your PDFs and ask questions about them.")


# =================================
# 2. Load API Key
# =================================

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("Groq API Key not found. Please check your .env file.")
    st.stop()


# =================================
# 3. Initialize Chat History
# =================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# =================================
# 4. PDF File Uploader
# =================================

uploaded_files = st.file_uploader(
    "Upload your PDF Files",
    type=["pdf"],
    accept_multiple_files=True
)


# =================================
# 5. PDF Text Extraction
# =================================

if uploaded_files:

    all_text = ""
    all_chunks = []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    for uploaded_file in uploaded_files:

        pdf_reader = PdfReader(
            BytesIO(uploaded_file.getvalue())
        )

        pdf_text = ""

        for page_number, page in enumerate(
            pdf_reader.pages,
            start=1
        ):

            page_text = page.extract_text() or ""

            pdf_text += page_text + "\n"

            # Text Chunking with Page Number

            chunks = text_splitter.split_text(page_text)

            for chunk in chunks:

                all_chunks.append({
                    "text": chunk,
                    "source": uploaded_file.name,
                    "page": page_number
                })

        all_text += pdf_text + "\n"

    st.success("PDFs uploaded successfully!")

    st.subheader("Extract PDF Text")

    st.text_area(
        "PDF Content",
        all_text,
        height=200
    )

    st.write("Total Characters:", len(all_text))

    st.subheader("Text Chunks")
    st.write("Total Chunks:", len(all_chunks))

    for i, chunk in enumerate(all_chunks[:3]):

        with st.expander(f"Chunk {i+1}"):

            st.write("Source:", chunk["source"])
            st.write("Page:", chunk["page"])
            st.write(chunk["text"])


    # =================================
    # 6. Convert Chunks into Documents
    # =================================

    documents = []

    for chunk in all_chunks:

        doc = Document(
            page_content=chunk["text"],
            metadata={
                "source": chunk["source"],
                "page": chunk["page"]
            }
        )

        documents.append(doc)


    # =================================
    # 7. Create Embeddings
    # =================================

    with st.spinner("Creating embeddings..."):

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        st.success("Embeddings created successfully!")


    # =================================
    # 8. Create FAISS Vector Database
    # =================================

    if not documents:
        st.warning("No readable text found in the uploaded PDFs.")
        st.stop()

    with st.spinner("Creating Vector Database..."):

        vector_store = FAISS.from_documents(
            documents=documents,
            embedding=embeddings
        )

        st.success("FAISS Vector Database created successfully!")


    # =================================
    # 9. Create Retriever
    # =================================

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 2}
    )


    # =================================
    # 10. Initialize Groq LLM
    # =================================

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        groq_api_key=groq_api_key
    )


    # =================================
    # 11. Create Prompt Template
    # =================================

    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are a helpful PDF assistant.

            Answer the question using only the given PDF context
            and conversation history.

            If the answer is not available in the PDF context,
            say that the information is not available in the PDF.

            Always give clear and simple answers.

            PDF Context:
            {context}
            """
        ),

        MessagesPlaceholder(variable_name="chat_history"),

        ("human", "{question}")

    ])


    # =================================
    # 12. Create RAG Chain
    # =================================

    rag_chain = prompt | llm | StrOutputParser()


    # =================================
    # 13. Display Previous Chat History
    # =================================

    st.subheader("Chat with Your PDF")

    for chat in st.session_state.chat_history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):

            st.write(chat["answer"])

            if "sources" in chat:

                st.write("Sources:")

                for source in chat["sources"]:

                    st.write(
                        f"PDF: {source['source']} | Page: {source['page']}"
                    )


    # =================================
    # 14. Chat Input and Answer Generation
    # =================================

    query = st.chat_input("Ask something about your PDF...")

    if query:

        with st.chat_message("user"):
            st.write(query)

        with st.chat_message("assistant"):

            with st.spinner("AI is thinking..."):

                # Retrieve Relevant Documents

                relevant_docs = retriever.invoke(query)

                # Create Context with Source and Page Number

                context = "\n\n".join(
                    f"Source: {doc.metadata['source']}, "
                    f"Page: {doc.metadata['page']}\n"
                    f"{doc.page_content}"
                    for doc in relevant_docs
                )

                # Prepare Conversation History

                chat_history = []

                for chat in st.session_state.chat_history:

                    chat_history.append(
                        HumanMessage(content=chat["question"])
                    )

                    chat_history.append(
                        AIMessage(content=chat["answer"])
                    )

                # Generate Answer

                answer = rag_chain.invoke({

                    "context": context,
                    "question": query,
                    "chat_history": chat_history

                })

                st.write(answer)

                # Collect Unique Sources and Page Numbers

                source_pages = sorted({
                    (
                        doc.metadata["source"],
                        doc.metadata["page"]
                    )
                    for doc in relevant_docs
                })

                st.write("Sources:")

                for source, page in source_pages:

                    st.write(
                        f"PDF: {source} | Page: {page}"
                    )

                sources = [

                    {
                        "source": source,
                        "page": page
                    }

                    for source, page in source_pages

                ]

        # Save Conversation

        st.session_state.chat_history.append({

            "question": query,
            "answer": answer,
            "sources": sources

        })


    # =================================
    # 15. Clear Chat
    # =================================

    if st.button("Clear Chat"):

        st.session_state.chat_history = []

        st.rerun()

else:

    st.info("Please upload at least one PDF to start chatting.")
