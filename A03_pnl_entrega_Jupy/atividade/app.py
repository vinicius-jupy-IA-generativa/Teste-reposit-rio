
from pathlib import Path

import streamlit as st
import joblib
import spacy

# Configuração da página
st.set_page_config(
    page_title="Triagem de suporte",
    page_icon="💻"
)

# Caminho da pasta onde está este arquivo
PASTA = Path(__file__).parent

# Carregamento dos modelos
@st.cache_resource
def carregar_modelos():
    modelo_categoria = joblib.load(
        PASTA / "modelo_categoria.pkl"
    )
    modelo_responsavel = joblib.load(
        PASTA / "modelo_responsavel.pkl"
    )
    return modelo_categoria, modelo_responsavel


# Carregamento do Spacy
@st.cache_resource
def carregar_nlp():
    return spacy.load("pt_core_news_sm")


# Verificar se os recursos foram carregados
try:
    modelo_categoria, modelo_responsavel = carregar_modelos()
    nlp = carregar_nlp()

except Exception as erro:
    st.error(
        "Não foi possível carregar os modelos ou o Spacy. "
        "Verifique se os arquivos .pkl foram gerados "
        "e estão na mesma pasta do app.py."
    )
    st.exception(erro)
    st.stop()


# Processamento do chamado
def analisar_chamado(texto_usuario):

    # Processamento linguístico
    doc = nlp(texto_usuario)

    # Identificação de entidades
    entidades = [
        (ent.text, ent.label_)
        for ent in doc.ents
    ]

    # Limpeza do texto, igual ao treinamento
    texto_limpo = " ".join([
        token.lemma_.lower()
        for token in doc
        if not token.is_punct and not token.is_space
    ])

    # Previsão da categoria
    categoria = modelo_categoria.predict([texto_limpo])[0]
    probs_categoria = modelo_categoria.predict_proba([texto_limpo])[0]
    confianca_categoria = max(probs_categoria) * 100

    # Previsão do profissional responsável
    responsavel = modelo_responsavel.predict([texto_limpo])[0]
    probs_responsavel = modelo_responsavel.predict_proba([texto_limpo])[0]
    confianca_responsavel = max(probs_responsavel) * 100

    return (
        categoria,
        confianca_categoria,
        responsavel,
        confianca_responsavel,
        entidades
    )


# Interface gráfica
st.title("💻 Triagem de suporte")
st.markdown(
    "Descreva o problema técnico para identificar "
    "a categoria e o profissional mais recomendado."
)

# Histórico do chat
if "messages" not in st.session_state:
    st.session_state.messages = []

# Exibir mensagens anteriores
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Campo de entrada
if prompt := st.chat_input(
    "Ex: O servidor parou de responder..."
):

    # Exibir mensagem do usuário
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    # Analisar chamado
    (
        categoria,
        confianca_categoria,
        responsavel,
        confianca_responsavel,
        entidades
    ) = analisar_chamado(prompt)

    # Montar resposta
    resposta_md = f"""
### Análise do chamado

- **Categoria identificada:** {categoria}
- **Confiança da categoria:** {confianca_categoria:.2f}%

### Profissional recomendado

- **Responsável:** {responsavel}
- **Confiança do responsável:** {confianca_responsavel:.2f}%
"""

    # Exibir entidades detectadas
    if entidades:
        resposta_md += "\n\n**Entidades detectadas:**"
        for ent in entidades:
            resposta_md += f"\n- {ent[0]} ({ent[1]})"

    # Ação sugerida pela categoria
    acoes = {
        "Infraestrutura": "Encaminhar para análise de infraestrutura.",
        "Acesso": "Verificar permissões e autenticação.",
        "Hardware": "Encaminhar para suporte de hardware.",
        "Software": "Verificar o sistema ou aplicativo informado."
    }

    resposta_md += (
        f"\n\n⚙️ **Ação sugerida:** "
        f"{acoes.get(categoria, 'Triagem manual necessária.')}"
    )

    # Exibir resposta
    with st.chat_message("assistant"):
        st.markdown(resposta_md)

    st.session_state.messages.append({
        "role": "assistant",
        "content": resposta_md
    })
