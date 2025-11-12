import streamlit as st
import os
import traceback
import speech_recognition as sr
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Import from local utility module
from langchain_utils import load_vector_store

def configure_page():
    """Configure Streamlit page settings"""
    st.set_page_config(
        page_title="CA-ThinkFlow",
        page_icon="💰",
        layout="wide"
    )

def get_response(query, chain, history):
    """
    Process query and manage conversation history with robust error handling
    
    Args:
        query (str): User's input query
        chain (RetrievalQA): LangChain retrieval QA chain
        history (list): Conversation history
    
    Returns:
        tuple: Response and updated history
    """
    history.append({"user": query})
    
    try:
        # Process the query using the chain with correct input keys
        result = chain({"query": query})  # Changed from "input" to "query"
        
        # Extract response, prioritizing different keys
        response = (
            result.get('answer') or 
            result.get('result') or 
            "Sorry, I couldn't find a precise answer."
        )
        
        history[-1]["response"] = response
    except Exception as e:
        error_msg = f"An error occurred: {str(e)}"
        st.error(error_msg)
        history[-1]["response"] = "Sorry, I encountered an issue processing your query."
        
        # Optional: Log the full traceback for debugging
        st.error(traceback.format_exc())
    
    return history[-1]["response"], history

def setup_llm_and_chain():
    """
    Setup Language Model and Retrieval QA Chain
    
    Returns:
        tuple: Configured LLM and QA Chain
    """
    try:
        # Initialize embeddings
        embedding_model = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        # Load vector store retriever
        retriever = load_vector_store(
            storing_path="vectorstore", 
            embedding_model=embedding_model
        )
        
        # Custom prompt template
        template = """
        You are a highly skilled financial expert specializing in comprehensive financial analysis and consulting. 
        Follow a methodical, step-by-step approach for every query.

        Context: {context}
        Question: {question}
        Provide a clear, concise, and professional answer based strictly on the context.
        """
        
        prompt = PromptTemplate(
            template=template, 
            input_variables=["context", "question"]
        )
        
        # Initialize LLM
        llm = Ollama(
            model="llama3.1", 
            temperature=0.7,
            verbose=True
        )
        
        # Create Retrieval QA Chain
        chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            chain_type="stuff",
            return_source_documents=True,
            chain_type_kwargs={
                'prompt': prompt,
                'verbose': True
            }
        )
        
        return llm, chain
    
    except Exception as e:
        st.error(f"Error setting up LLM and Chain: {e}")
        st.error(traceback.format_exc())
        return None, None

def add_custom_css():
    """Add custom CSS for enhanced UI"""
    st.markdown("""
    <style>
    .stButton button {
        width: 200px;
        height: 60px;
        font-size: 16px;
        border-radius: 10px;
        background-color: #2C3E50;
        color: white;
        transition: all 0.3s ease;
    }
    .stButton button:hover {
        background-color: #34495E;
        transform: scale(1.05);
    }
    </style>
    """, unsafe_allow_html=True)

def main():
    # Configure page
    configure_page()
    
    # Add custom styling
    add_custom_css()
    
    # Set page title
    st.title("CA-ThinkFlow 🪙💰💱")
    st.subheader("Your AI Financial Consultant")
    
    # Setup LLM and Chain
    llm, chain = setup_llm_and_chain()
    
    if not chain:
        st.error("Failed to initialize the AI assistant. Please check your configurations.")
        return
    
    # Initialize session state
    if 'history' not in st.session_state:
        st.session_state['history'] = []
    
    # Predefined query buttons
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("Tax Benefits - Rental Income"):
            st.session_state['user_query'] = "What are the tax benefits for rental income in India?"
    
    with col2:
        if st.button("Property Tax Resolution"):
            st.session_state['user_query'] = "What are the tax implications when selling a property in India?"
    
    with col3:
        if st.button("Employment Tax"):
            st.session_state['user_query'] = "How does TDS work on salary income in India?"
    
    with col4:
        if st.button("ITR Filing Process"):
            st.session_state['user_query'] = "What is the process to file an Income Tax Return (ITR) in India?"
    
    # User query input
    user_query = st.text_input(
        "Enter your financial question:", 
        value=st.session_state.get('user_query', "")
    )
    
    # Process query if provided
    if user_query:
        with st.spinner('Analyzing your query...'):
            response, st.session_state['history'] = get_response(
                user_query, 
                chain, 
                st.session_state['history']
            )
        
        st.success(response)
    
    # Conversation history sidebar
    with st.sidebar:
        st.header("Conversation History")
        for entry in reversed(st.session_state['history'][-5:]):  # Show last 5 entries
            st.markdown(f"**Q:** {entry['user']}")
            st.markdown(f"**A:** {entry['response']}")
            st.markdown("---")

if __name__ == "__main__":
    main()