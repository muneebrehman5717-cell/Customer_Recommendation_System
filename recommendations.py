import pandas as pd
from io import StringIO 
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

csv_data="""Items,Ali,Ahmed,Sara
Shirt,5,1,4
Jeans,4,2,5
Shoes,1,5,4
Jacket,2,4,3"""

df=pd.read_csv(StringIO(csv_data))
df=df.set_index("Items")

# Naye customer ki ratings (Shirt, Jeans, Shoes, Jacket)
naya_customer=np.array([[2, 1, 4, 5]]) 
user_sim=cosine_similarity(naya_customer,df.T)
best_match_index=user_sim.argmax()
best_match_user=df.T.index[best_match_index]

best_user_ratings=df[best_match_user]
# Hum sirf wo item suggest karenge jo naye customer ne nahi khareeda
new_customer_items = naya_customer[0]
unseen_items = df.index[new_customer_items == 0] 
# (Agar data mein 0 nahi hai to sabse zyada rating wala item suggest karein)
recommendation = best_user_ratings.idxmax()

print("--- Muneeb's Recommendation Report ---")
print(f"Naye customer ki pasand sab se zyada {best_match_user} se milti hai.")
print(f"To naye customer ko '{recommendation}' khareedne ka mashwara diya jata hai.")
