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

#---------------------------------------------------------------------------------
#ETAPA 2: CARREGAMENTO DO DATASET
#---------------------------------------------------------------------------------
print ("carregando dataset...")
df = pd.read_csv("dataset_chamados.csv") #lê o arquivo de chamados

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
#ETAPA 5: DIVISÃO DOS DADOS EM TREINO E TESTE
#---------------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df['texto-preproc'],
    df['categoria'],
    test_size=0.2
)
#divide os dados em dois grupos: X são os textos da coluna "texto" e y são os dados de "categoria", eles são divididos em treino (80%) e teste (20%) do modelo de ML

#---------------------------------------------------------------------------------
#ETAPA 6: CRIAÇÃO DO PIPELINE DE MACHINE LEARNING
#---------------------------------------------------------------------------------
model_pipeline = make_pipeline(
    TfidfVectorizer(), #converte o texto preprocessamento em umas matriz numérica
    MultinomialNB() #recebe os números gerados pelo tf_idf e aprende a relacionar os padrões com as categorias
)
model_pipeline.fit(X_train,y_train) #treinamento do modelo

#---------------------------------------------------------------------------------
#ETAPA 7: SALVAMENTO DO MODELO TREINADO
#---------------------------------------------------------------------------------

joblib.dump(model_pipeline,"modelo_triagem.pkl")



