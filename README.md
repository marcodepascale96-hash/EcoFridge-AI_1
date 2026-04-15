# EcoFridge-AI_1
import numpy as np
from sklearn.linear_model import LogisticRegression

# 1. Prepariamo i dati (Mock Data)
# Caratteristiche (Input): [Giorni alla scadenza, Volte mangiato nell'ultima settimana]
X = np.array([
    [1, 0], [2, 0], [1, 1], [5, 2], [7, 5], 
    [10, 8], [14, 10], [3, 1], [0, 0], [2, 5]
])

# Etichette (Output): 1 = sprecato (buttato), 0 = consumato
y = np.array([1, 1, 1, 0, 0, 0, 0, 1, 1, 0])

# 2. Inizializziamo e addestriamo il modello di Regressione Logistica
model = LogisticRegression()
model.fit(X, y)

def predict_waste(days, frequency):
    """Prevede la probabilità di spreco di un alimento."""
    new_data = np.array([[days, frequency]])
    
    # Calcoliamo la probabilità (0-1)
    probability = model.predict_proba(new_data)[0][1]
    
    # Decisione binaria (0 o 1)
    prediction = model.predict(new_data)[0]
    
    return probability, prediction

# 3. Testiamo il modello con un nuovo alimento
# Esempio: Uno yogurt che scade tra 2 giorni e l'hai mangiato 0 volte nell'ultima settimana
days_left = 2
user_freq = 0

prob, decision = predict_waste(days_left, user_freq)

print(f"--- EcoFridge Analysis ---")
print(f"Giorni rimasti: {days_left}")
print(f"Frequenza d'uso: {user_freq}")
print(f"Probabilità di spreco: {prob:.2%}")

if decision == 1:
    print("⚠️ Attenzione: È molto probabile che questo cibo vada sprecato. Cerca una ricetta!")
else:
    print("✅ Tutto sotto controllo: Probabilmente lo consumerai in tempo.")
