#Etapa 1 : importar os modulos necessários
import pandas as pd #ferramenta para trabalhar com tabelas
import joblib #lib para salvas e carregar modelos de machine learning
import matplotlib.pyplot as plt
import seaborn as sns


#libs do scikit-learn (toolset de IA e Machine Learn
from sklearn.ensemble import RandomForestClassifier #algoritimo de previsão
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score #classes de analise desempenho
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split #classes para dividir e validar o modelo
from sklearn.pipeline import Pipeline #monta o fluxo de criação do modelo
from sklearn.preprocessing import StandardScaler #padronizar numeros

#ETAPA 2 : LER O ARQUIVO .CSV
try:
    print ('Carregando arquivo churn_data.csv')
    df = pd.read_csv('churn_data.csv')
    print  (f"Sucesso. {len(df)} linhas importadas.")

except FileNotFoundError:
    print('Erro: Arquivo não Encontrado.')
    exit ()

#ETAPA 3: Pré- processamento dos dados
#3.1 separando perguntas (x) de repostas (y) 
X = df.drop('cancelou', axis=1) #tudo menos a coluna cancelou
y = df['cancelou'] #variavel algo (resposta)

#3.2 dividir treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size= 0.2, random_state=42, stratify=y
)
#test_size - define que 20¢ dosdados vão para teste
#random_state - quantidade de vezes que os dados são embaralhados
#stratify - realiza uma divisão justa entre dados de treino/teste
# y 1500 cancelaram | 1500 permanceram

print ("\n Dados processados.")

#ETAPA 4: TREINAMENTO DO MODELO E PREVISÃO DE DADOS
#4.1 criação de pipeline
modelo_churn = Pipeline ([
    ('padronizador', StandardScaler()),
    ('classificador', RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3, #exige no minimo com 3 amostragens com 3 variaveies da nossa tabela
        random_state=42,
        n_jobs=-1 #quantiade de nucleso utilizada pela maquina (-1 indica que todos os nucleos do processador estão sendo utilizadados)
        )),
])
#4.2 Comanfo fit (treinar/ajustar)
modelo_churn.fit(X_train,y_train)#usar o padronizador e o classificador nesse conjunto apenas

# Validação cruzada estratificada com 5 divisões
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

resultados_cv = cross_val_score(
    modelo_churn,
    X_train,
    y_train,
    cv=cv,
    scoring="roc_auc"
)

print("\nROC AUC em cada divisão:", resultados_cv.round(3))
print(f"Média do ROC AUC: {resultados_cv.mean():.3f}")
print(f"Desvio padrão: {resultados_cv.std():.3f}")

#4.3 comando predict (prever)
previsoes = modelo_churn.predict(X_test)
probabilidades = modelo_churn.predict_proba(X_test)[:,1]
# Matriz de confusão: linhas = valores reais; colunas = previsões
matriz = confusion_matrix(y_test, previsoes, labels=[0, 1])

print("\nMatriz de confusão:")
print(matriz)
print(f"Falsos negativos: {matriz[1, 0]}")

plt.figure(figsize=(6, 5))
sns.heatmap(
    matriz,
    annot=True,                 # mostra os números nas células
    fmt="d",                    # exibe números inteiros
    cmap="Blues",
    xticklabels=["Não cancelou (0)", "Cancelou (1)"],
    yticklabels=["Não cancelou (0)", "Cancelou (1)"]
)
plt.title("Matriz de Confusão — Auditoria do Modelo")
plt.xlabel("Previsão do modelo")
plt.ylabel("Resultado real")
plt.tight_layout()
plt.savefig("matriz_auditoria.png", dpi=300)
plt.show()
plt.close()

# Avaliação do modelo
print("\nRelatorio de classificacao:")
print(classification_report(y_test, previsoes))

auc = roc_auc_score(y_test, probabilidades)
print(f"ROC AUC: {auc:.3f}")

#não cancelar (0) | cancelar (1)
#0.3               |  0.7
#[:,1] quer dizer "pague só a coluna de indice 1 e guarde so a probavilidade de cancelamento"

#ETAPA 5: DEPLOY (SALVAMENTO O TRABALHO)
joblib.dump(modelo_churn, 'modelo_churn_v1.pkl')
print('Modelo de ML salvo com sucesso.')

# Novas previsões usando o limite de 35%
previsoes_035 = (probabilidades >= 0.35).astype(int)

print("\nRelatório com limite de 0.35:")
print(classification_report(y_test, previsoes_035))