import streamlit as st
from PIL import Image
import requests


st.title("Imagenette Classifier")

api_url = 'http://127.0.0.1:8000/predict'

uploaded_file = st.file_uploader('Сурот жуктонуз', type=['png', 'jpg', 'jpeg'])
if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.image(image, caption='Жуктолгон сурот', width=200)

    if st.button('Pred'):
        files = {'file': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}

        try:
            response = requests.post(api_url, files=files)

            if response.status_code == 200:
                result = response.json()
                st.success(f"Бул суроттогу: {result['result']}")
            else:
                st.error(f"Ката API {response.text}")
        except requests.exceptions.ConnectionError:
            st.error("Фастапиге кошулган жок")

        except Exception as e:
            st.error(f"Ката болду: {e}")



        except Exception as e:
            st.error(f" Ката болду: {e}")