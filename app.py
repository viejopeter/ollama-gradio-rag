import gradio as gr
from rag_pipeline import answer_question
from config import settings


# This helper function processes inputs from the Gradio UI and passes them to our RAG pipeline.
def run_rag(file_path, query):
    if not file_path:
        return "Please upload a PDF file."
    if not query.strip():
        return "Please enter a question."
    # Delegate the actual extraction, database building, and LLM querying to the pipeline.
    return answer_question(file_path, query)


# Construct the web UI layout using Gradio's Blocks (a low-level flexible API for layouts).
with gr.Blocks(title="RAG Chatbot") as demo:
    gr.Markdown("# PDF RAG Chatbot")
    gr.Markdown("Upload a PDF and ask questions about its content.")

    # Create a side-by-side row containing the upload widget and question input box.
    with gr.Row():
        file_input = gr.File(
            label="Upload PDF",
            file_types=[".pdf"],
            file_count="single",
            type="filepath",  # "filepath" passes the local temporary path of the uploaded file to Python.
        )
        query_input = gr.Textbox(
            label="Question",
            lines=3,
            placeholder="Ask something about the PDF..."
        )

    # Add the action button and the output box where the answer will appear.
    run_button = gr.Button("Ask")
    output_box = gr.Textbox(label="Answer", lines=10)

    # Wire up the button click event:
    # When clicked, call 'run_rag' with inputs from 'file_input' and 'query_input',
    # and send the return value directly into 'output_box'.
    run_button.click(
        fn=run_rag,
        inputs=[file_input, query_input],
        outputs=output_box,
    )

# Launch the Gradio web server.
if __name__ == "__main__":
    demo.launch(
        server_name=settings.server_name,
        server_port=settings.server_port,
        share=True,       # Generates a temporary public gradio.live link to share the web app.
        show_error=True,  # Displays stack trace errors in the UI for easier debugging.
    )