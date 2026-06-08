import os
from pathlib import Path
import numpy as np
import google.generativeai as genai
from dotenv import load_dotenv

# Carregar chave da API
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


# ============================================
# PARTE 1: EMBEDDINGS COM GEMINI
# ============================================

def carregar_documentos(pasta="dados"):
    """Lê todos os arquivos .txt da pasta"""
    documentos = []
    for arquivo in Path(pasta).glob("*.txt"):
        with open(arquivo, 'r', encoding='utf-8') as f:
            texto = f.read()
            documentos.append({
                "nome": arquivo.name,
                "texto": texto
            })
    return documentos


def gerar_embedding(texto):
    """Gera embedding usando a sintaxe correta do Gemini"""
    try:
        # Usar o modelo correto com a sintaxe da biblioteca
        resultado = genai.embed_content(
            model="models/gemini-embedding-001",
            content=texto
        )
        # O retorno já é um vetor numpy
        return np.array(resultado['embedding'])
    except Exception as e:
        print(f"  ✗ Erro: {e}")
        return None


def buscar_documentos_relevantes(pergunta, documentos, embeddings_cache, top_k=2):
    """Encontra os documentos mais similares à pergunta"""
    emb_pergunta = gerar_embedding(pergunta)
    if emb_pergunta is None:
        return []

    resultados = []
    for i, doc in enumerate(documentos):
        emb_doc = embeddings_cache[i]
        if emb_doc is not None:
            similaridade = np.dot(emb_pergunta, emb_doc) / (np.linalg.norm(emb_pergunta) * np.linalg.norm(emb_doc))
            resultados.append((similaridade, doc))

    resultados.sort(reverse=True)
    return [doc for sim, doc in resultados[:top_k]]


# ============================================
# PARTE 2: RAG COM GEMINI
# ============================================

def responder_pergunta(pergunta, documentos, embeddings_cache):
    """Responde usando RAG com Gemini"""
    documentos_relevantes = buscar_documentos_relevantes(pergunta, documentos, embeddings_cache)

    if not documentos_relevantes:
        return {
            "resposta": "Não consegui encontrar documentos relevantes para responder.",
            "fontes": []
        }

    contexto = "\n\n".join([doc["texto"] for doc in documentos_relevantes])

    prompt = f"""Você é um assistente útil. Responda a pergunta usando APENAS as informações do contexto abaixo.

CONTEXTO:
{contexto}

PERGUNTA: {pergunta}

RESPOSTA:"""

    try:
        model = genai.GenerativeModel('gemini-2.5-flash-lite')
        resposta = model.generate_content(prompt)

        return {
            "resposta": resposta.text,
            "fontes": [doc["nome"] for doc in documentos_relevantes]
        }
    except Exception as e:
        return {
            "resposta": f"Erro ao chamar o Gemini: {e}",
            "fontes": []
        }


# ============================================
# PARTE 3: INTERFACE SIMPLES
# ============================================

def main():
    print("=" * 50)
    print("🤖 CHATBOT RAG COM GOOGLE GEMINI")
    print("=" * 50)
    print("Carregando documentos...")

    documentos = carregar_documentos()

    if not documentos:
        print("⚠️ Nenhum documento encontrado na pasta 'dados/'")
        return

    print(f"✓ {len(documentos)} documentos carregados")

    print("🔄 Gerando embeddings dos documentos...")
    embeddings_cache = []
    for doc in documentos:
        print(f"  Processando {doc['nome']}...")
        emb = gerar_embedding(doc["texto"])
        embeddings_cache.append(emb)
        if emb is not None:
            print(f"  ✓ {doc['nome']} concluído")
        else:
            print(f"  ✗ Falha em {doc['nome']}")

    if all(emb is None for emb in embeddings_cache):
        print("\n❌ Erro: Nenhum embedding foi gerado. Verifique sua chave de API.")
        return

    print("\n✅ Sistema pronto! Digite 'sair' para encerrar\n")

    while True:
        print("-" * 50)
        pergunta = input("💬 Você: ").strip()

        if pergunta.lower() in ['sair', 'quit', 'exit', 'fim']:
            print("👋 Até logo!")
            break

        if not pergunta:
            continue

        print("🤔 Processando...")

        resultado = responder_pergunta(pergunta, documentos, embeddings_cache)

        print(f"\n🤖 Assistente: {resultado['resposta']}")

        if resultado['fontes']:
            print(f"\n📚 Fontes: {', '.join(resultado['fontes'])}")
        print()


if __name__ == "__main__":
    main()