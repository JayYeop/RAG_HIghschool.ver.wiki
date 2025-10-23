**rag_core.py 기능 명세서 및 코드 분석**

이 문서는 rag_core.py 파일의 구조와 각 함수의 역할을 설명하여, 프로젝트의 핵심 백엔드 로직에 대한 이해를 돕는 것을 목표로 합니다.

**1. 라이브러리 그룹 (Library Groups)**

파일 상단에 있는 import 구문들은 프로젝트의 기능을 구성하는 '부품'들입니다. 역할에 따라 크게 3가지 그룹으로 나눌 수 있습니다.

그룹 A: 기본 및 유틸리티 라이브러리

동작(기능) 설명:

Python의 기본 라이브러리들로, 파일 경로 처리, 데이터 저장 및 로딩(직렬화), 환경 변수 관리, 이미지 데이터 인코딩 등 프로젝트 전반에 걸쳐 필요한 기본적인 유틸리티 기능을 수행합니다.

관련 코드 구문:
import os
import pickle
from dotenv import load_dotenv
import base64
import json
import re
from fpdf import FPDF

그룹 B: LangChain 기반 RAG 핵심 라이브러리

동작(기능) 설명:

RAG(검색 증강 생성) 파이프라인을 구축하고 실행하는 데 필요한 모든 핵심 부품들입니다. LLM(두뇌), 임베딩 모델(번역기), 문서 로더(눈), 텍스트 분할기(분쇄기), 벡터 저장소(도서관), 리트리버(사서), 체인(조립 라인) 등의 역할을 수행합니다.

관련 코드 구문:

from langchain_core.messages import HumanMessage, AIMessageChunk

from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import (
    TextLoader, UnstructuredWordDocumentLoader, UnstructuredPowerPointLoader, UnstructuredPDFLoader
)

from langchain_community.vectorstores.faiss import FAISS

from langchain.storage import InMemoryStore

from langchain.retriever import ParentDocumentRetriever

from langchain_core.output_parsers import StrOutputParser

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_core.documents import Document

from langchain.chains import create_history_aware_retriever, create_retrieval_chain

from langchain.chains.combine_documents import create_stuff_documents_chain

**2. 함수 그룹 (Function Groups)**

파일에 정의된 함수들은 크게 5가지 역할 그룹으로 나눌 수 있습니다.

그룹 1: 설정 및 준비 (Setup & Preparation)

동작(기능) 설명:

RAG 파이프라인을 구동하기 전에 필요한 모델 객체, 데이터 전처리기, 유틸리티 함수들을 준비하는 그룹입니다.

관련 함수 및 코드:

load_models(api_provider, api_key)

역할: 사용자가 선택한 AI 제공사('NVIDIA' 또는 'Google')에 따라, LangChain에서 사용할 llm(언어모델)과 embedder(임베딩모델) 객체를 생성하여 반환합니다.

get_splitters()

역할: 텍스트를 검색에 용이한 '자식 청크'와 컨텍스트 제공에 용이한 '부모 청크'로 나누기 위한 RecursiveCharacterTextSplitter 도구들을 생성하여 반환합니다.
한 줄 요약 - 문서를 어떻게 나눌 것인지, 판단하는 함수임
image_to_base64(image_file)

역할: Streamlit의 이미지 파일 객체를 AI Vision 모델이 이해할 수 있는 텍스트 형태(Base64)로 인코딩합니다.

그룹 2: 데이터 처리 및 지식 베이스 구축 (Data Ingestion & KB Construction)

동작(기능) 설명:

사용자가 업로드한 원본 파일(PDF, DOCX, PNG 등)을 읽어 들여 AI가 검색할 수 있는 형태의 '지식 베이스(KB)'로 구축하고, 이를 파일로 저장하거나 업데이트하는 모든 과정을 담당합니다.

관련 함수 및 코드:

load_and_process_documents(llm, directory)

역할: 지정된 폴더에서 다양한 문서 파일을 스캔합니다. PDF, DOCX 같은 텍스트 문서는 UnstructuredPDFLoader 등을 사용해 표를 포함한 구조화된 텍스트로 변환하고, PNG, JPG 같은 이미지 파일은 Vision 모델(describe_image_with_vision 호출)을 통해 상세한 텍스트 설명으로 변환합니다. 최종적으로 처리된 모든 텍스트를 Document 객체 리스트로 반환합니다.

describe_image_with_vision(llm, image_path)

역할: 이미지 파일 경로를 입력받아, Google Vision LLM을 호출하여 이미지에 대한 상세한 텍스트 설명을 생성합니다. 이는 RAG의 일부로 이미지를 텍스트화하는 데 사용됩니다.
한 줄 요약 -LLM 눈 달아주기

create_and_save_retriever(llm, embedder, kb_name)

역할: [새로운 KB 생성] load_and_process_documents로 문서를 처리하고, 내용이 비어있는 문서를 필터링한 후, ParentDocumentRetriever 전략에 따라 FAISS 벡터 DB와 docstore를 생성하여 파일로 저장합니다.

load_retriever(embedder, kb_name)

역할: [기존 KB 로딩] 파일로 저장된 FAISS 인덱스와 docstore를 읽어들여, ParentDocumentRetriever 객체를 메모리로 로드합니다.

update_and_save_retriever(llm, embedder, kb_name)

역할: [KB 업데이트] 기존에 로드된 retriever에 새로운 문서를 추가하여 DB를 업데이트하고, 변경사항을 다시 파일로 저장합니다.

**그룹 3: 대화형 RAG 실행 (Conversational RAG Execution)**

동작(기능) 설명:

구축된 지식 베이스를 바탕으로, 사용자의 질문과 이전 대화 내용을 이해하여 최종 답변을 생성하고 전달하는 '실행' 그룹입니다.

관련 함수 및 코드:

create_conversational_rag_chain(llm, retriever, ...)

역할: llm, retriever, 프롬프트들을 조합하여, 대화의 맥락을 이해하는 **최종 RAG 파이프라인(체인)**을 구축하여 반환합니다. 이 체인은 "후속 질문 재구성"과 "답변 생성"의 두 단계로 구성됩니다.

get_response(user_input, chat_history, rag_chain)

역할: app.py로부터 사용자 질문과 대화 기록을 받아 rag_chain을 실행하고, 생성되는 답변과 참고 자료(sources)를 **스트리밍 방식(yield)**으로 app.py에 실시간 전달합니다.

**그룹 4: Vision 분석 (Standalone Vision Feature)**

동작(기능) 설명:

지식 베이스(RAG)를 사용하지 않고, 사용자가 UI에서 직접 업로드한 이미지에 대해 질문하고 답변을 받는 독립적인 부가 기능 그룹입니다.
(RAG 없는 그냥 vision은 Gemini 2.5 Flash를 쓰는 거랑 똑같기에, 프로젝트 의미가 없음 => Vision RAG 사용추천)
관련 함수 및 코드:

get_response_with_vision_from_file(...) / get_response_with_vision_from_url(...)

역할: 사용자가 새로 업로드한 이미지나 URL을 보고 질문에 답변하는 독립적인 Vision 기능입니다.

get_fused_vision_rag_response(...)

역할: [하이브리드 기능] 독립 Vision 기능과 RAG를 결합합니다. 새로 업로드된 이미지를 보고 키워드를 추출한 뒤, 그 키워드로 기존 지식 베이스를 검색하여 종합적인 답변을 생성합니다.

**그룹 5: 학습 노트 생성 (Learning Note Generation)**

동작(기능) 설명:

대화가 끝난 후, 전체 내용을 요약하여 PDF 학습 자료로 만들어주는 부가 기능 그룹입니다.

관련 함수 및 코드:

stream_study_guide_optimized(llm, chat_history)

역할: 긴 대화 기록을 효율적으로 처리하기 위해, 먼저 LLM을 호출하여 대화 내용을 짧게 요약하고, 그 요약본을 바탕으로 다시 LLM을 호출하여 최종 학습 노트를 Markdown 형식으로 스트리밍 생성합니다.

save_markdown_to_pdf(markdown_content)

역할: 생성된 Markdown 텍스트를 입력받아, fpdf2 라이브러리를 사용하여 디자인된 PDF 파일(바이트 데이터)로 변환합니다. PDFWithHeaderFooter, write_formatted_line 등의 헬퍼 클래스/함수를 사용하여 정교한 레이아웃을 구현합니다.