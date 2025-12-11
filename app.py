import streamlit as st
import validators
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader,UnstructuredURLLoader

##streamlit app
st.set_page_config(page_title="Summarize Text from YouTube or Website")
st.title("Summarize Text from YouTube or Website")
load_dotenv()

os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
api_key=os.getenv("GROQ_API_KEY")
llm=ChatGroq(api_key=api_key,model="llama-3.1-8b-instant")
##Url to be summarized
generic_url=st.text_input("URL",label_visibility="collapsed")

prompt_template="""
Provide a summary of the following content:
Content:{text}
"""
prompt=PromptTemplate(template=prompt_template,input_variables=["text"])




if st.button("NOTES"):
    ##Validate all the inputs:
    if not generic_url.strip():
        st.error("Please provide the information")
    elif not validators.url(generic_url):
        st.error("Please enter a valid URL.")
    else:
        try:
            with st.spinner("Waiting..."):
                ##loading the website or yt data
                if "youtube.com" in generic_url:
                    loader=YoutubeLoader.from_youtube_url(generic_url,add_video_info=False,language=["en","en-US"])
                else:
                    loader=UnstructuredURLLoader(urls=[generic_url],ssl_verify=False,
                    header={"User-Agent":"Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"})
                docs=loader.load()
                ##Chain for Summarization
                chain=load_summarize_chain(llm=llm,chain_type="stuff",prompt=prompt,input_key="text")
                output_summary=chain.invoke({"text":docs})
                st.success(output_summary.get("output_text"))
        except Exception as e:
            st.error(f"Exception: {e}")