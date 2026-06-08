# 🤖 RAG Básico em Python puro

Um exemplo **simplificado** de RAG (Retrieval-Augmented Generation) usando apenas Python e Gemini.

## 🎯 O que este projeto faz?

1. Lê documentos `.txt` de uma pasta
2. Quando você faz uma pergunta, busca os documentos mais relevantes
3. Usa o ChatGPT para responder **baseado apenas nesses documentos**

## 🚀 Como rodar

### 1. Clone o repositório
```bash
git clone https://github.com/andredipaulo/rag-gemini.git
````
### 2. Installe os requisitos
```bash
pip install -r requirements.txt
````
### 3. Configure sua chave de API do Gemini. 
Geralmente isso é feito criando um arquivo `.env` ou exportando 
uma variável de ambiente, por exemplo:
export GOOGLE_API_KEY="sua_chave_aqui"

No Windows PowerShell:
```bash
$env:GEMINI_API_KEY="sua_chave_aqui"
````

### 4. Depois rode o projeto, por exemplo:
```bash
python3 main.py
```