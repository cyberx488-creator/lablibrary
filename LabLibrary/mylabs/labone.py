#Write a program to demonstrate the working of the decision tree based ID3 algorithm. Use an 
appropriate data set for building the decision tree and apply this knowledge to classify a new 
sample. 
 
import pandas as pd 
from sklearn.tree import DecisionTreeClassifier, plot_tree 
from sklearn.preprocessing import LabelEncoder 
import matplotlib.pyplot as plt 
 
# Create dataset 
data = { 
    'Outlook': ['Sunny','Sunny','Overcast','Rain','Rain','Rain', 
                'Overcast','Sunny','Sunny','Rain','Sunny', 
                'Overcast','Overcast','Rain'], 
    'Temperature': ['Hot','Hot','Hot','Mild','Cool','Cool', 
                    'Cool','Mild','Cool','Mild','Mild', 
                    'Mild','Hot','Mild'], 
    'Humidity': ['High','High','High','High','Normal','Normal', 
                 'Normal','High','Normal','Normal','Normal', 
                 'High','Normal','High'], 
    'Wind': ['Weak','Strong','Weak','Weak','Weak','Strong', 
             'Strong','Weak','Weak','Weak','Strong','Strong', 
             'Weak','Strong'], 
    'Play': ['No','No','Yes','Yes','Yes','No','Yes', 
             'No','Yes','Yes','Yes','Yes','Yes','No'] 
} 
 
df = pd.DataFrame(data) 
 
# Encode categorical values 
encoders = {} 
for col in df.columns: 
encoders[col] = LabelEncoder() 
df[col] = encoders[col].fit_transform(df[col]) 
# Split data 
X = df.drop('Play', axis=1) 
y = df['Play'] 
# Train ID3-based decision tree 
model = DecisionTreeClassifier(criterion='entropy', random_state=0) 
model.fit(X, y) 
# Display decision tree 
plt.figure(figsize=(12, 7)) 
plot_tree(model, feature_names=X.columns, 
class_names=encoders['Play'].classes_, 
filled=True) 
plt.show() 
# Predict new sample 
sample = pd.DataFrame([{ 
'Outlook': encoders['Outlook'].transform(['Sunny'])[0], 
'Temperature': encoders['Temperature'].transform(['Cool'])[0], 
'Humidity': encoders['Humidity'].transform(['High'])[0], 
'Wind': encoders['Wind'].transform(['Strong'])[0] 
}]) 
prediction = model.predict(sample) 
print("New Sample:", sample) 
print("Predicted Class:", encoders['Play'].inverse_transform(prediction)[0]) 
