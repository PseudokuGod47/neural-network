import os   #os ---> we can access stuff from our pc
import numpy as np
from streamlit_drawable_canvas import st_canvas
from PIL import Image
import streamlit as st  #st ---> making websites
import streamlit.components.v2 as components
import re
import json
from datetime import datetime, timezone
from datetime import timedelta

#firebase
import firebase_admin
from firebase_admin import credentials, firestore
from firebase_admin import auth

if not firebase_admin._apps:
    cred = credentials.Certificate(
        json.loads(st.secrets["firebase_admin_json"])
    )

    firebase_admin.initialize_app(cred)

db = firestore.client()
    
login_button = components.component( #BUILT-IN STREAMLIT API SYNTAX TO CREATE JS, HTML, CSS WIDGETS WITHIN PYTHON
    "google_login_button",
    html="""
        <button id="login">
            🌐 Sign in with Google
        </button>
    """,
    css="""
        #login {
            padding: 10px 16px;
            border: 1px solid #ccc;
            border-radius: 8px;
            background: white;
            color: #222;
            cursor: pointer;
            font-size: 14px;
        }

        #login:hover {
            background: #f0f0f0;
        }
    """,
    js="""
        import { initializeApp } from
            "https://www.gstatic.com/firebasejs/11.10.0/firebase-app.js";
        
        import {
            getAuth,
            GoogleAuthProvider,
            signInWithPopup
        } from "https://www.gstatic.com/firebasejs/11.10.0/firebase-auth.js";

        const firebaseConfig = {
          apiKey: "AIzaSyBpPRoRZJr4yOcV9yGUMDJEABnBioZWEW4",
          authDomain: "neural-network-5bb1c.firebaseapp.com",
          projectId: "neural-network-5bb1c",
          storageBucket: "neural-network-5bb1c.firebasestorage.app",
          messagingSenderId: "1034832418682",
          appId: "1:1034832418682:web:108e7e80e05566c4e6e8c3",
          measurementId: "G-QTJT28ZE10"
        };

        const app = initializeApp(firebaseConfig);
        const auth = getAuth(app);
        const provider = new GoogleAuthProvider();


        
        export default function(component) {
            const { parentElement, setTriggerValue } = component;
            const button = parentElement.querySelector("#login");
        
            async function login() {
                try {
                    const result = await signInWithPopup(auth, provider);
                    const idToken = await result.user.getIdToken();
        
                    setTriggerValue("id_token", idToken);
                }
                catch (error) {
                    console.error("Google sign-in failed:", error);
                    setTriggerValue("auth_error", error.message);
                }
            }
        
            button.onclick = login;
        }
    """
)

result = login_button(
    on_id_token_change=lambda: None,
    on_auth_error_change=lambda: None
)

if result.id_token:
    decoded = auth.verify_id_token(result.id_token)
    st.session_state["uid"] = decoded["uid"]
    st.session_state["email"] = decoded.get("email")

if result.auth_error:
    st.error(f"Firebase Auth Error: {result.auth_error}")

if "uid" in st.session_state:
    st.success(f"Signed in as {st.session_state['email']}")

import subprocess   #used to run a code in the background of another code
import sys  #sys ---> only used once here, to tell system stuff (eg: this is an executable)
import pandas as pd #pd ---> Used to work with data to make tables and lots of stuff


# This is how we create tabs within our streamlit page (single list with commas)
Training, Testing, Graphs, AI_MODELS = st.tabs(["TRAINING OUR NEURAL NETWORK", "TESTING OUR NEURAL NETWORK", "WATCH THE PROGRESS", "YOUR MODELS (Sign-in to view)"])

#session_state can hold variables tht are updated silently in the background and are UNIVERSAL

if "model_ready" not in st.session_state:
    st.session_state.model_ready = False
#These variables can be used THROUGHOUT our webpage (not restricted to a single tab)



#with is used to define stuff tht happens WITHIN a single tab
#these commands are executed top to bottom like html
#BUT, every time the user clicks on a WIDGET (a button, smth clickable?)
#the code is RERUN from TOP TO BOTTOM
#loops only loop through ONCE in a single RUN

#So, if you want blocks of code that run forever or continuously in the BG,
#Then, you use FRAGMENTS!!!! (  syntax: @fragment(run_every="Xs") )
#Such bg processes are put in functions in fragments
with Training:
    # region MARKUP STUFF
    #st.header ---> Its like html header tag
    st.header("First, you will have to train the neural network")

    #st.number_input ---> takes a number input in a dialog box
    eta = st.number_input("Enter the learning rate (eg: 0.01): ", min_value=0.000, max_value=10.000, value=0.010, step=0.001, format="%0.3f")
    epochs = st.number_input("Enter the number of epochs (eg: 3): ", min_value=1, max_value=1000, value=3)

    st.write("Click on the button below to start training,\n And a live terminal will pop up")
    # endregion


    def save_model_to_firestore(uid, npz_bytes, model_name):
        CHUNK_SIZE = 850000
        slices = [npz_bytes[i : i + CHUNK_SIZE] for i in range(0, len(npz_bytes), CHUNK_SIZE)]
    
        new_model_file = db.collection("users").document(uid).collection("models").document()
        new_model_file.set({
            "name": model_name,
            "saved_at": datetime.now(timezone.utc),
            "accuracy": st.session_state.test_acc,
            "epochs": st.session_state.epochs,
            "learning rate": st.session_state.trained_eta,
            "total_slices": len(slices)
        })
    
        for index, piece in enumerate(slices):
            new_model_file.collection("chunks").document(str(index)).set({
                "index": index,
                "data": piece
            })

    #As this fragment doesn't have a param, it runs forever in the background
    @st.fragment()
    def training():
        
        #if st.button auto-creates a button and waits for it to be clicked
        if st.button('TRAIN'):
            st.session_state.model_ready = False    #this variable is used LATER...
            st.session_state.trained_eta = eta
            #We make sure the previously exported model is REMOVED so the one exported after
            #current training is exported (js for safety rly...)
            if os.path.exists("AI_Model.npz"):
                os.remove("AI_Model.npz")


            st.write("Training neural network... Please wait...")


            #cmd ---> We give sm info telling what file to open as a subprocess, and further
            #give AI_streamlit.py sm info abt eta and epochs it can use for its logic
            #"-u" ---> unbuffered output, makes sure the stdout (standard output print stuff basically)
            #is flushed (sent/printed) immediately
            cmd = [
                sys.executable,
                "-u",
                "AI_streamlit.py",
                str(eta),
                str(epochs)
            ]


            #THIS IS FOR TERMINAL, we also open the AI file and run it as a subprocess
            #We write to the training log txt file which is gonna be displayed as our
            #custom command terminal in the webpage
            with open("training_log.txt", "w") as log_file:
                process = subprocess.Popen(  #Open the ai file as subprocess so it runs in the bg
                    cmd,
                    stdout=log_file, #returns any printed messages from the file
                    stderr=subprocess.STDOUT, #same as above, STDOUT takes only errors printed
                )

            #process is simply a reference of the acc AI code, we can use it to track
            #its attributes. for eg: we can check whether the AI code has finished or not
            st.session_state.process = process
    training()


    #We update metrics to use for graphs every half a second as a fragment
    @st.fragment(run_every="0.5s")
    def update_metrics():

        #We create a session_state property to store the metrics as a nested dictionary
        if "epoch_history" not in st.session_state:
            st.session_state.epoch_history = {}


        #We open the metric file to which AI_streamlit.py writes its metrics to
        try:
            with open("metric.txt", "r") as f:
                lines = f.readlines()
                #readlines() gets stuff line by line as it is, includes the trailing newline
        except FileNotFoundError:   #If file isn't found, we retreat
            return

        #We create a temp dictionary which we would reference using session_state
        history = {}
        #We go line by line
        for line in lines:
            chunks = line.strip().split(",")    #strip() removes any spaces and '\n'

            epoch = int(chunks[0])
            sample = int(chunks[1])
            loss = float(chunks[2])

            #At the start of a new epoch, we create a key in our history
            if epoch not in history:
                history[epoch] = []

            #We append a metric dictionary in the epoch key
            history[epoch].append({
                "horizontal": sample,
                "vertical": loss
            })

        st.session_state.epoch_history = history
    update_metrics()


    #We render the on-screen terminal every half a second
    @st.fragment(run_every="0.5s")
    def render_terminal():
        try:
            with open("training_log.txt", "r") as f:
                log = f.read()  #We get the entire stdout as a single string with \n included

                process = st.session_state.get("process")   #used to track our AI code



                # region EXPORT_CHECK
                if (
                        process is not None     #Makes sure we even have a process saved
                        and process.poll() is not None  #Makes sure our code has finished, doesn't tell if it finished successfully or not
                        and process.returncode == 0 #returncode==0 means success
                        and os.path.isfile("AI_Model.npz")  #make sure such file exists
                ):
                    st.session_state.model_ready = True #if all that was true it means our
                                                        # AI has been trained
                    acc_match = re.search(r"Testing completed! Accuracy: ([\d.]+)%", log)
                    epoch_match = re.search(r"Epoch 1/(\d+) completed!", log)
                    
                    st.session_state.test_acc = float(acc_match.group(1)) if acc_match else 0.0
                    st.session_state.epochs = int(epoch_match.group(1)) if epoch_match else 1

                # endregion

        except FileNotFoundError:
            log = "Waiting for training output..."

        st.code(log)    #st.code gives a cmd terminal layout by default

        # region DEBUGGING
        st.write("Model ready:", st.session_state.model_ready)
        st.write("Current folder:", os.getcwd())
        st.write("Model file exists:", os.path.isfile("AI_Model.npz"))
        st.write("Completion marker:", "---" in log)
        # endregion

        #GET EXPORT FUNCTIONALITY READY

        # GET EXPORT FUNCTIONALITY READY
        if st.session_state.model_ready:
            try:
                # 1. Read the trained file bytes
                with open("AI_Model.npz", "rb") as file:
                    model_bytes = file.read()

                st.markdown("### Export Model Settings")

                custom_name = st.text_input(
                    "Name your model file:",
                    value="AI_Model",
                    key="custom_model_name"
                )

                if not custom_name.endswith(".npz"):
                    custom_name += ".npz"

                st.download_button(
                    label="DOWNLOAD MODEL",
                    data=model_bytes,
                    file_name=custom_name,
                    mime="application/octet-stream",
                    key="export_ai"
                )


                if "uid" in st.session_state:
                    if st.button("☁️ SAVE MODEL TO ACCOUNT"):
                        save_model_to_firestore(st.session_state["uid"], model_bytes, custom_name)
                        st.success(f"Saved '{custom_name}' to your account!")
                else:
                    st.info("Sign in with Google to save models to your account.")

            except FileNotFoundError:
                st.error("Model file 'AI_Model.npz' not found. Please run the training pipeline first.")
    render_terminal()


with Graphs:

    st.header("Progress Graphs:")
    st.write("Here, you can view the progress of the neural network dynamically as and when you train it")

    @st.fragment(run_every="1s")
    def render_charts():
        #Check for the epoch_history
        if not st.session_state.epoch_history:
            st.info("Waiting for training metrics...")
            return


        for epoch_num in sorted(st.session_state.epoch_history.keys()):
            #markdown is a way to use HTML stuff like headers, ### is a small header
            st.markdown(f"### Epoch: {epoch_num}")
            records = st.session_state.epoch_history[epoch_num]
            st.write(f"Epoch {epoch_num}: {len(records)} points")


            if records:
                #We use pandas to get the data into a dataframe
                df = pd.DataFrame(st.session_state.epoch_history[epoch_num])
                #We use streamlit's default line graph functionality
                st.line_chart(df, x="horizontal", y="vertical", x_label="Samples trained on", y_label="Loss")

    #notice it is not fragmented...
    def render_bars():
        try:
            with open("bar.txt", "r") as file:
                values = file.read().strip().split(",")
    
            y = [int(value) for value in values]
    
            bar = pd.DataFrame({
                "Digit": range(10),
                "Correct Prediction Count": y
            })
    
            st.bar_chart(
                bar,
                x="Digit",
                y="Correct Prediction Count"
            )
        except FileNotFoundError:
            pass

    @st.fragment(run_every="0.1s")
    def render_bars_when_ready():
        try:
            with open("metric.txt", "r") as file:
                total_lines = file.readlines()
    
            st.write("Metrics found:", len(total_lines))
            st.write("Expected metrics:", 120 * epochs)
    
            if len(total_lines) >= 120 * epochs:
                render_bars()
        except FileNotFoundError:
            pass

    render_charts()
    render_bars_when_ready()


with Testing:
    st.write("TESTING TAB IS RUNNING")
    st.header("Here, you can individually test the trained neural network")
    st.markdown("## Draw a digit (0-9) below")

    #Create 2 columns in such ratio
    col1, col2 = st.columns([3, 1])

    with col1:
        bg_image = Image.new("RGBA", (500, 500), (0, 0, 0, 255))
        canvas_result = st_canvas(
            fill_color="rgba(0, 0, 0, 255)",
            stroke_width=25,
            stroke_color="white",
            background_image=bg_image,
            width=500,
            height=500,
            drawing_mode="freedraw",
            key="canvas",
            return_image_data=True
        )

    with col2:
        st.write("### Controls & Predictions")
        st.write("I suggest you don't draw rubbish 😅")

        if st.button("🗑️ CLEAR MODEL", use_container_width=True):
            save_path_testing = os.path.join(os.getcwd(), "AI_Model_Testing.npz")
            if os.path.exists(save_path_testing):
                os.remove(save_path_testing)
            st.success("Model cleared!")

        if "uid" in st.session_state:
            uid = st.session_state["uid"]
            docs = (
                db.collection("users")
                .document(uid)
                .collection("models")
                .order_by("saved_at", direction=firestore.Query.DESCENDING)
                .stream()
            )
            saved_models = []
            for d in docs:
                model_info = d.to_dict()   # Gets {"name": "My Model", "accuracy": 96.0, ...}
                model_info["id"] = d.id    # Adds the Firestore document ID so we can find its "chunks" folder later!
                saved_models.append(model_info)

            if saved_models:
                selected_model = st.selectbox(
                "Select a Saved Cloud Model",
                options=saved_models,
                format_func=lambda m: f"{m['name']} ({m['accuracy']:.1f}% acc)"
                )

            if st.button("☁️ LOAD CLOUD MODEL", use_container_width=True):
                st.session_state["active_model_name"] = f"Cloud: {selected_model['name']}"
                    # 1. Fetch all slices in order (0, 1, 2...)
                chunks_ref = (
                    db.collection("users")
                    .document(uid)
                    .collection("models")
                    .document(selected_model["id"])
                    .collection("chunks")
                    .order_by("index")
                    .stream()
                )
                
                full_npz_bytes = b""          # Start with an empty bytes container
    
                for c in chunks_ref:
                    slice_dict = c.to_dict()  # Convert Firestore doc -> {"index": 0, "data": b"..."}
                    piece = slice_dict["data"]
                    full_npz_bytes += piece   # Glue this 850 KB slice onto the end
    
                save_path_testing = os.path.join(os.getcwd(), "AI_Model_Testing.npz")
                with open(save_path_testing, "wb") as f:
                    f.write(full_npz_bytes)
    
                st.success(f"Loaded '{selected_model['name']}'!")
        else:
            st.caption("No saved cloud models found yet.")

        # Safe browser file upload pipeline
        uploaded_model = st.file_uploader("Import AI Model (.npz)", type=["npz"], key="model_uploader")

        if uploaded_model is not None:
            st.session_state["active_model_name"] = f"Local: {uploaded_model.name}"
            save_path_testing = os.path.join(os.getcwd(), "AI_Model_Testing.npz")
            with open(save_path_testing, "wb") as f:    #wb is for all non text stuff
                                                        #where b is binary
                f.write(uploaded_model.getbuffer())     #gets raw binary data
            st.success("AI imported successfully!")


        if "active_model_name" in st.session_state:
            st.caption(f"🟢 Active model ready: **{st.session_state['active_model_name']}**")
        # Inference processing button
        if st.button("PREDICT", key="predict", use_container_width=True):

            if canvas_result is not None and canvas_result.image_data is not None:
                raw = canvas_result.image_data[:, :, 0] #GETS JUST THE RED CHANNEL, AND ENTIRE HEIGHT AND WIDTH
                img_500 = Image.fromarray(raw)
                img_28 = img_500.resize((28, 28), Image.Resampling.LANCZOS)
                final_img = np.array(img_28)

                np.save("test.npy", final_img)

                cmd_testing = [
                    sys.executable,
                    "-u",
                    "AI_testing.py"
                ]

                process_testing = subprocess.Popen(cmd_testing)
                return_code = process_testing.wait()

                if return_code == 0:
                    with open("prediction.txt", "r") as file:
                        test_prediction = file.read()
                    st.write(f"PREDICTION: {test_prediction}")
            else:
                st.error("Please draw something on the canvas first!")

with AI_MODELS:
    if "uid" not in st.session_state:
        st.info("Sign in with Google to view your saved AI models.")
    else:
        uid = st.session_state["uid"]
        docs = (
            db.collection("users")
            .document(uid)
            .collection("models")
            .order_by("saved_at", direction=firestore.Query.DESCENDING)
            .stream()
        )
        saved_models = []
        for doc in docs:
            info = doc.to_dict()
            info["id"] = doc.id
            saved_models.append(info)

        if not saved_models:
            st.write("No saved models yet.")
        else:
            for m in saved_models:
                ist_time = m["saved_at"] + timedelta(hours=5, minutes=30)
                date_str = ist_time.strftime("%b %d, %Y at %I:%M %p")
                with st.container(border=True):
                    st.subheader(m["name"])
                    if st.button("🗑️ Delete", key=f"del_{m['id']}"):
                        model_ref = db.collection("users").document(uid).collection("models").document(m["id"])


                        # 1. Delete all byte slices inside the "chunks" folder first
                        for chunk_doc in model_ref.collection("chunks").stream():
                            chunk_doc.reference.delete()

                        # 2. Delete the main metadata document
                        model_ref.delete()
                        st.rerun()
                    st.caption(f"Saved on {date_str} IST")
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Testing Accuracy", f"{m['accuracy']:.2f}%")
                    col2.metric("Epochs", m["epochs"])
                    col3.metric("Learning Rate (η)", m["learning rate"])
