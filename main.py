import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score


# ------------------------------
# 1. Load Dataset
# ------------------------------
data = pd.read_excel("medical.xlsx")


# ------------------------------
# 2. Encode Categorical Columns
# ------------------------------
le_gender = LabelEncoder()
le_smoker = LabelEncoder()

# Fit encoders on the lowercased versions of the original columns
le_gender.fit(data['Gender'].str.lower())
le_smoker.fit(data['Smoker'].str.lower())

# Transform the columns in the DataFrame to their encoded integer values
data['Gender'] = le_gender.transform(data['Gender'].str.lower())
data['Smoker'] = le_smoker.transform(data['Smoker'].str.lower())


# ------------------------------
# 3. Define Features and Target
# (Income is not used for prediction)
# ------------------------------
# Correct column names to match the DataFrame
X = data[['Age', 'Gender', 'BMI', 'Children', 'Smoker']]
y = data['Medical_Charges'] # Correct target column name


# ------------------------------
# 4. Train Test Split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ------------------------------
# 5. Train Model
# ------------------------------
model = LinearRegression()
model.fit(X_train, y_train)


# ------------------------------
# 6. Check Accuracy
# ------------------------------
y_pred = model.predict(X_test)
print("Model Accuracy (R2 Score):", r2_score(y_test, y_pred))


# ==============================
# 7. Prediction Function
# ==============================

def predict_insurance():

    print("\nEnter Details for Prediction")

    # Age
    age = int(input("Enter Age (18-65): "))

    if age < 18 or age > 65:
        print("❌ Age must be between 18 and 65")
        return


    # Gender
    gender_input = input("Enter Gender (male/female): ").lower() # Renamed to avoid confusion with encoded variable

    if gender_input not in ['male', 'female']:
        print("❌ Invalid gender")
        return


    # BMI
    bmi = float(input("Enter BMI (10-50): "))

    if bmi < 10 or bmi > 50:
        print("❌ Invalid BMI")
        return


    # Children condition
    if age >= 22:

        children = int(input("Enter Number of Children (0-10): "))

        if children < 0 or children > 10:
            print("❌ Invalid number of children")
            return

    else:
        children = 0
        print("Children automatically set to 0 because age is below 22")


    # Income (collected but not used)
    income = float(input("Enter Annual Income (>0): ")) # This input is taken but not used in prediction

    if income <= 0:
        print("❌ Income must be positive")
        return


    # Smoker
    smoker_input = input("Smoker? (yes/no): ").lower() # Renamed to avoid confusion with encoded variable

    if smoker_input not in ['yes', 'no']:
        print("❌ Invalid smoker input")
        return


    # Years of insurance
    try:
        years = int(input("Enter number of years for insurance (1-5): ").strip())
    except ValueError:
        print("❌ Invalid input for years. Please enter a whole number.")
        return

    if years < 1 or years > 5:
        print("❌ Insurance allowed only for 1 to 5 years")
        return


    # Real insurance rule
    MAX_COVERAGE_AGE = 65

    if age + years > MAX_COVERAGE_AGE:
        print("❌ Insurance coverage cannot exceed age 65")
        return


    # Encoding user inputs
    gender_encoded = le_gender.transform([gender_input])[0]
    smoker_encoded = le_smoker.transform([smoker_input])[0]


    # Create a DataFrame for the prediction input to maintain column order and names
    prediction_input = pd.DataFrame([[age, gender_encoded, bmi, children, smoker_encoded]],
                                    columns=X_train.columns)

    # Base prediction (1 year)
    base_cost = model.predict(prediction_input)[0]


    # Year-wise calculation
    total_cost = 0

    print("\nYear-wise Insurance Cost:")

    for i in range(1, years + 1):

        yearly_cost = base_cost * i
        print(f"Year {i}: ₹", round(yearly_cost, 2))

        total_cost += yearly_cost


    # Total insurance cost
    print("\nTotal Insurance Cost for", years, "years: ₹", round(total_cost, 2))


# Run prediction
predict_insurance()



