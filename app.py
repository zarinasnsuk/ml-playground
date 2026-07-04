import base64
from io import BytesIO
from sklearn.model_selection import train_test_split
from flask import Flask, render_template, request
from matplotlib.figure import Figure
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt 
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
import io  
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


app = Flask(__name__)

data = pd.read_csv('house_bishkek.csv')

class_num_created = False


@app.route("/")
def index():
    return render_template("index.html")

 



@app.route("/logistic_regression")
def logistic_regression():
    df = pd.read_csv('iris.csv')
    x = df.copy()
    y = x.pop('Species')

    fig = plt.Figure()
    ax = fig.subplots()
    ax.scatter(x.iloc[:, 0], x.iloc[:, 1])
    buf = BytesIO()
    fig.savefig(buf, format="png")
    data = base64.b64encode(buf.getbuffer()).decode("ascii")
    info = df.describe().to_html()
    return render_template("logistic_regression.html", info=info, df=df.head().to_html(), plot_data=data)

@app.route("/train_logistic_regression", methods=["POST", "GET"])
def train_logistic_regression():
    data = pd.read_csv('iris.csv')
    info = data.describe().to_html()

    X = data[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']]
    y = data['Species']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    model_score = model.score(X_test, y_test)
    intercept = model.intercept_
    coefficients = model.coef_

    fig, ax = plt.subplots()

    for target_name in data['Species'].unique():
        target_indices = data['Species'] == target_name
        ax.scatter(X_test.loc[target_indices, 'SepalLengthCm'], X_test.loc[target_indices, 'SepalWidthCm'], 
                   label=target_name)

    plt.xlabel('Sepal Length (cm)')
    plt.ylabel('Sepal Width (cm)')
    plt.title('Logistic Regression Classification')

    buf = BytesIO()
    fig.savefig(buf, format="png")
    plot_data = base64.b64encode(buf.getbuffer()).decode("ascii")

    return render_template("logistic_regression.html", model_score=model_score, plot_data=plot_data, info=info, df=data.head().to_html(), intercept=intercept, coefficients=coefficients)







@app.route("/linear_regression")
def linear_regression():
    data = pd.read_csv('house_bishkek.csv')
    info = data.describe().to_html()
    column_names = data.columns

    X = data[['area']]
    y = data[['price_usd']]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    fig, ax = plt.subplots()
    ax.scatter(X_test, y_test, color='blue')
    plt.xlabel('area')  
    plt.ylabel('price_usd')  
    plt.title('Linear Regression')

    buf = BytesIO()
    fig.savefig(buf, format="png")
    plot_data = base64.b64encode(buf.getbuffer()).decode("ascii")

    return render_template("linear_regression.html", column_names=column_names, df=data.head().to_html(), x_values=data['area'].unique(), y_values=data['price_usd'].unique(), plot_data=plot_data, info=data.describe().to_html())

@app.route("/train_linear_regression", methods=["POST", "GET"])
def train_linear_regression():
    if request.method == "POST":
        x_values = request.form.get("area")
        y_values = request.form.get("price_usd")
    
    data = pd.read_csv('house_bishkek.csv')
    X = data[['area']]
    y = data[['price_usd']]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    model_score = model.score(X_test, y_test)
    intercept = model.intercept_
    coefficients = model.coef_

    fig, ax = plt.subplots()
    ax.scatter(X_test, y_test, color='blue')
    ax.plot(X_test, y_pred, color='red', linewidth=2)
    plt.xlabel('area')  
    plt.ylabel('price_usd')  
    plt.title('Linear Regression')

    buf = BytesIO()
    fig.savefig(buf, format="png")
    plot_data = base64.b64encode(buf.getbuffer()).decode("ascii")

    return render_template("linear_regression.html", model_score=model_score, intercept=intercept, coefficients=coefficients, plot_data=plot_data, x_values=data['area'].unique(), y_values=data['price_usd'].unique(), df=data.head().to_html(), info=data.describe().to_html())





@app.route("/random_forest")
def random_forest():
    df = pd.read_csv('iris.csv')
    x = df.copy()
    y = x.pop('Species')

    fig = plt.Figure()
    ax = fig.subplots()
    ax.scatter(x.iloc[:, 0], x.iloc[:, 1])

    buf = BytesIO()
    fig.savefig(buf, format="png")
    data = base64.b64encode(buf.getbuffer()).decode("ascii")
    info = df.describe().to_html()
    return render_template("random_forest.html", plot=data, info=info, df=df.head(10).to_html())

@app.route("/train_model", methods=["POST"])
def train_model():
    df = pd.read_json('iris_with_class_num.json')

    x = df.copy()
    y = x.pop('Class_Num')

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)

    x = pd.get_dummies(x)

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    clf = RandomForestClassifier(random_state=42)
    clf.fit(x_train, y_train)

    fig = plt.Figure()
    ax = fig.subplots()
    ax.scatter(x_test.iloc[:, 0], x_test.iloc[:, 1], c=clf.predict(x_test))

    buf = BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)

    data = base64.b64encode(buf.read()).decode("ascii")

    y_pred = clf.predict(x_test)
    score = accuracy_score(y_test, y_pred)

    return render_template("random_forest.html", plot=data, info=df.describe().to_html(), df=df.head().to_html(), score=f"Score: {score:.2f}")


if __name__ == "__main__":
    app.run(debug=True, port=8000, threaded=False)
