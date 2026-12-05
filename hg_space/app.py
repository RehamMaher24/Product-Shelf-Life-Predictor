import gradio as gr
import pandas as pd
import joblib
import spaces

@spaces.GPU
def _gpu_check():
    pass
model = joblib.load("best_model.pkl")

PRODUCT_TYPES = ['Bakery', 'Dairy', 'Meat', 'Produce', 'Snacks']
PACKAGE_TYPES = ['Carton', 'Glass', 'Paper', 'Plastic']
ADDITIVES = ['No_additive', 'Preservative_A', 'Preservative_B']

def predict(product_type, package_type, additives, storage_temperature, humidity):
    row = pd.DataFrame([{
        "product_type": product_type,
        "package_type": package_type,
        "additives": additives,
        "storage_temperature": storage_temperature,
        "humidity": humidity,
    }])
    days = float(model.predict(row)[0])
    return f"Estimated shelf life: about {round(days)} days ({days:.1f})"

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Dropdown(PRODUCT_TYPES, value=PRODUCT_TYPES[0], label="Product type"),
        gr.Dropdown(PACKAGE_TYPES, value=PACKAGE_TYPES[0], label="Package type"),
        gr.Dropdown(ADDITIVES, value=ADDITIVES[0], label="Additives"),
        gr.Slider(0.0, 10.0, value=5.2, step=0.1, label="Storage temperature"),
        gr.Slider(30.0, 90.0, value=60.4, step=0.5, label="Humidity"),
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Product Shelf Life Predictor",
    description="Choose the product details and press Submit to get the estimated shelf life in days.",
    examples=[['Produce', 'Glass', 'Preservative_B', 2.2, 36.6], ['Meat', 'Glass', 'Preservative_B', 0.0, 36.7], ['Dairy', 'Carton', 'Preservative_B', 5.1, 70.3]],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()
