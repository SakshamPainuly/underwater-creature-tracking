"""Export readable notebook definitions for reuse with a trained model."""
import ast
from pathlib import Path


def notebook_definition(name):
    """Read the latest executed definition from IPython's cell history."""
    from IPython import get_ipython

    shell = get_ipython()
    if shell is None:
        raise RuntimeError("Run this export helper inside the Kaggle notebook.")
    for source in reversed(shell.history_manager.input_hist_raw):
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in reversed(tree.body):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name:
                return ast.unparse(node) + "\n"
    raise RuntimeError(f"Run the cell defining {name} before exporting the model.")


def export_processing_code(destination):
    """Save model-side processing only; notebook execution uses live definitions."""
    imports = "from dataclasses import dataclass, asdict\nimport numpy as np\nimport cv2\n"
    source = imports + "\n" + notebook_definition("ProcessingConfig")
    source += "\n" + notebook_definition("preprocess_bgr")
    Path(destination).write_text(source)


def export_inference_code(destination):
    imports = (
        "from pathlib import Path\nimport argparse\nimport hashlib\nimport json\n"
        "import cv2\nfrom ultralytics import YOLO\n"
        "from underwater_processing import ProcessingConfig, preprocess_bgr\n"
    )
    source = imports + "\n" + notebook_definition("predict")
    source += "\n" + notebook_definition("prediction_cli")
    source += '\nif __name__ == "__main__":\n    prediction_cli()\n'
    Path(destination).write_text(source)
