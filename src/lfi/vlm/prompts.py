"""Verbatim prompts from ICCV 2025 Supplementary Material (X_suppl.tex)."""

PROMPT_1_CLS = (
    "If you are doing an image classification task, what is the foreground and "
    "what is the background? The answer format is as follows: "
    "{'foreground':{}, 'background':{}}. "
    "Please choose the foreground word from the list below: {class_list}"
)

PROMPT_2_CLS = (
    "If you are doing an image classification task, What is the object in the picture? "
    "Answer the question using a single word or phrase."
)

PROMPT_3_CLS = "Please describe the object in the picture in detail."

PROMPT_DENSE_DET = (
    "If you are doing an object detection task, please tell me if there is/are "
    "{tgt_obj} in this image. The answer format is as follows: "
    "Yes, there is/are {tgt_obj} in the image, and the background is {background}."
)
