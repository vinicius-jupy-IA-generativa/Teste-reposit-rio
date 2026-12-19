#---------------------------------------------------------------------------------
#ETAPA 1: IMPORTAÇÃO DAS BIBLIOTECAS
#---------------------------------------------------------------------------------
import pandas as pd #lib para trabalhar com planilhas/tabelas
from sklearn.naive_bayes import MultinomialNB
import spacy #lib para trabalhar com processamento de linguagem natural
import joblib #lib para exportar e importar modelos de machine learning
from sklearn.feature_extraction.text import TfidfVectorizer #tf-idf tranforma palavras em números
from sklearn.pipeline import make_pipeline #coneta as etapas do processamento
from sklearn.model_selection import train_test_split #divide os dados em dados de teste e dados de treino
from sklearn.metrics import classification_report #gera um relatório com o desempenho da classiificação do modelo
from pathlib import Path

#---------------------------------------------------------------------------------
#ETAPA 2: CARREGAMENTO DO DATASET
#---------------------------------------------------------------------------------
print ("carregando dataset...")
caminho_arquivo = Path(__file__).parent / "dataset_chamados_com_responsavel.csv" #lê o arquivo de chamados

df = pd.read_csv(caminho_arquivo) 

print("Colunas disponíveis:", df.columns.tolist())
print("Quantidade de chamados:", len(df))
print(df.head())

#---------------------------------------------------------------------------------
#ETAPA 3: CARREGAMENTO DO MODELO DE LINGUAGEM DO SPACY
#---------------------------------------------------------------------------------
nlp = spacy.load("pt_core_news_sm") #carrega o modelo de linguagem da spacy treinado para entender a língua portuguesa

#---------------------------------------------------------------------------------
#ETAPA 4: PRÉ-PROCESSAMENTO DE TEXTOS
#---------------------------------------------------------------------------------
def preproc(texto):
    doc = nlp(texto)

    return " ".join([ #junta todo o texto processado
        token.lemma_.lower() #retorna todas as palavras para forma base(singular, infinitivo) e deixa todas as letras minusculas
        for token in doc
        if not token.is_punct #ignora todos os sinais de pontuação e caracteres especiais
    ])
#os computadores estão funcionando!
#token.lemma -> O computador estar funcionar! - 
#_.lower() -> O computador estar funcionar! - joga tudo pro singular
#if not token.is_punct -> o computador estar funcionar - tira as pontuações e acentuações 

print("processando chamados, pode levar alguns segundos...")

df['texto-preproc'] = df['texto'].apply(preproc)
#aplica a função preproc na coluna "texto" do dataset_chamados.csv e salva os textos pré-processados numa coluna nova chamada "texto-preproc"


#---------------------------------------------------------------------------------
# ETAPA 5: DIVISÃO DOS DADOS EM TREINO E TESTE
#---------------------------------------------------------------------------------

# Remove chamados com descrições repetidas
df = df.drop_duplicates(subset="texto").copy()

# Define os dados de entrada
X = df["texto-preproc"]

# Define os dois resultados que o modelo deverá aprender
y_categoria = df["categoria"]
y_responsavel = df["responsável"]

# Combinação utilizada para manter a distribuição das classes
df["grupo"] = (
    df["categoria"].astype(str) + "_" +
    df["responsável"].astype(str)
)

# Divide os dados em treinamento (80%) e teste (20%)
X_train, X_test, y_cat_train, y_cat_test, y_resp_train, y_resp_test = train_test_split(
    X,
    y_categoria,
    y_responsavel,
    test_size=0.2,
    random_state=42,
    stratify=df["grupo"]
)

print("Divisão dos dados concluída!")
print("Dados de treinamento:", len(X_train))
print("Dados de teste:", len(X_test))


#---------------------------------------------------------------------------------
# ETAPA 6: CRIAÇÃO DOS PIPELINES DE MACHINE LEARNING
#---------------------------------------------------------------------------------

# MODELO 1: CLASSIFICAÇÃO DE CATEGORIAS

print("Treinando modelo de categorias...")

modelo_categoria = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    MultinomialNB()
)

modelo_categoria.fit(X_train, y_cat_train)


# MODELO 2: CLASSIFICAÇÃO DE RESPONSÁVEIS

print("Treinando modelo de responsáveis...")

modelo_responsavel = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    MultinomialNB()
)

modelo_responsavel.fit(X_train, y_resp_train)

print("Treinamento dos modelos concluído!")


#---------------------------------------------------------------------------------
# ETAPA 7: AVALIAÇÃO DOS MODELOS
#---------------------------------------------------------------------------------

print("\nAVALIAÇÃO DO MODELO DE CATEGORIAS")

y_cat_pred = modelo_categoria.predict(X_test)

print(classification_report(
    y_cat_test,
    y_cat_pred,
    zero_division=0
))


print("\nAVALIAÇÃO DO MODELO DE RESPONSÁVEIS")

y_resp_pred = modelo_responsavel.predict(X_test)

print(classification_report(
    y_resp_test,
    y_resp_pred,
    zero_division=0
))


#---------------------------------------------------------------------------------
# ETAPA 8: SALVAMENTO DOS MODELOS TREINADOS
#---------------------------------------------------------------------------------

joblib.dump(modelo_categoria, "modelo_categoria.pkl")

joblib.dump(modelo_responsavel, "modelo_responsavel.pkl")

print("Modelos salvos com sucesso!")
