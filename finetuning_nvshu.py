# Check if we are using a Mac (Apple Silicon MPS) and set the device accordingly
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, Seq2SeqTrainer, Seq2SeqTrainingArguments, default_data_collator
from torch.utils.data import Dataset
from PIL import Image
import torch
import pandas as pd
import os
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments
from sklearn.model_selection import train_test_split
import evaluate
from tqdm import tqdm



# Detect if MPS is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
# Load the pre-trained TrOCR processor and model
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-stage1")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-stage1")
model.to(device)

df = pd.read_csv('nvshu500iy.csv')  # Make sure the file path is correct

# Check the first few rows of the dataframe
df.head()

print(df.head())
# Assuming the Nüshu column contains the Nüshu text and we use "nushu_{index}.png" for image names
df['file_name'] = df.index + 1  # Adjust to match the image numbering (e.g., "nushu_1.png")
df['file_name'] = df['file_name'].apply(lambda x: f"nushu_{x}.png")  # Construct the image file name

def evaluate_model_accuracy(model, processor, dataset, max_samples=None):
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    cer_metric = evaluate.load("cer")
    
    predictions = []
    references = []
    exact_matches = 0

    with torch.no_grad():
        for i, sample in enumerate(tqdm(dataset)):
            if max_samples and i >= max_samples:
                break

            pixel_values = sample["pixel_values"].unsqueeze(0).to(device)  # [1, 3, H, W]
            labels = sample["labels"]

            # Decode label
            label_ids = labels.tolist()
            label_ids = [token if token != -100 else processor.tokenizer.pad_token_id for token in label_ids]
            label_text = processor.tokenizer.decode(label_ids, skip_special_tokens=True)

            # Generate prediction
            generated_ids = model.generate(pixel_values)
            pred_text = processor.tokenizer.decode(generated_ids[0], skip_special_tokens=True)

            predictions.append(pred_text)
            references.append(label_text)

            if pred_text.strip() == label_text.strip():
                exact_matches += 1

            if i < 5:
                print(f"\nSample {i+1}")
                print(f"▶ Ground Truth : {label_text}")
                print(f"▶ Prediction   : {pred_text}")

    cer = cer_metric.compute(predictions=predictions, references=references)
    acc = exact_matches / len(predictions)

    print(f"\n🧠 Character Error Rate (CER): {cer:.4f}")
    print(f"🎯 Exact Match Accuracy      : {acc:.4f}")
    return cer, acc

# class NushuChineseDataset(Dataset):
#     def __init__(self, image_folder, df, processor, max_target_length=128):
#         self.image_folder = image_folder
#         self.df = df
#         self.processor = processor
#         self.max_target_length = max_target_length

#     def __len__(self):
#         return len(self.df)

#     def __getitem__(self, idx):
#         # Get the Nüshu image path and corresponding Chinese text
#         image_path = os.path.join(self.image_folder, self.df['file_name'][idx])  # Construct full image path
#         nushu_text = self.df.iloc[idx]["Nushu"]  # Adjust column name if needed

#         # Open the image
#         image = Image.open(image_path).convert("RGB")

#         # Process the image using the TrOCR processor (ViT + text normalization)
#         encoding = self.processor(images=image, return_tensors="pt")

#         # Ensure pixel_values are correctly processed
#         pixel_values = encoding["pixel_values"]

#         # Process the Nüshu text (labels) for the decoder
#         labels = self.processor.tokenizer(nushu_text, padding="max_length", truncation=True, max_length=self.max_target_length).input_ids

#         # Make sure PAD tokens are ignored by the loss function
#         labels = [label if label != self.processor.tokenizer.pad_token_id else -100 for label in labels]

#         return {"pixel_values": pixel_values.squeeze(), "labels": torch.tensor(labels)}

class NushuChineseDataset(Dataset):
    
    def __init__(self, image_folder, df, processor, max_target_length=128):
        self.image_folder = image_folder
        self.df = df
        self.processor = processor
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        image_path = os.path.join(self.image_folder, self.df['file_name'][idx])
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        nushu_text = self.df.iloc[idx]["Nushu"]
        image = Image.open(image_path).convert("RGB")
        
        encoding = self.processor(images=image, return_tensors="pt")
        pixel_values = encoding["pixel_values"][0]  # 更安全的写法

        labels = self.processor.tokenizer(
            nushu_text,
            padding="max_length",
            truncation=True,
            max_length=self.max_target_length
        ).input_ids
        labels = [label if label != self.processor.tokenizer.pad_token_id else -100 for label in labels]

        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(labels, dtype=torch.long)
        }

class IAMDataset(Dataset):
    def __init__(self, root_dir, df, processor, max_target_length=128):
        self.root_dir = root_dir
        self.df = df
        self.processor = processor
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # get file name + text 
        file_name = self.df['file_name'][idx]
        text = self.df['Nushu'][idx]
        # prepare image (i.e. resize + normalize)
        image = Image.open(self.root_dir + file_name).convert("RGB")
        pixel_values = self.processor(image, return_tensors="pt").pixel_values
        # add labels (input_ids) by encoding the text
        labels = self.processor.tokenizer(text, 
                                          padding="max_length", 
                                          max_length=self.max_target_length).input_ids
        # important: make sure that PAD tokens are ignored by the loss function
        labels = [label if label != self.processor.tokenizer.pad_token_id else -100 for label in labels]

        encoding = {"pixel_values": pixel_values.squeeze(), "labels": torch.tensor(labels)}
        return encoding

def compute_metrics(pred):
    labels_ids = pred.label_ids
    pred_ids = pred.predictions

    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    labels_ids[labels_ids == -100] = processor.tokenizer.pad_token_id
    label_str = processor.batch_decode(labels_ids, skip_special_tokens=True)

    cer = cer_metric.compute(predictions=pred_str, references=label_str)

    return {"cer": cer}


# Set image folder path
image_folder = 'nvshu_png_images'  # Replace with actual path

# Initialize the dataset
train_dataset = NushuChineseDataset(image_folder=image_folder, df=df, processor=processor)

# Verify the first item in the dataset
encoding = train_dataset[0]

train_df, test_df = train_test_split(df, test_size=0.2)

train_df.reset_index(drop=True, inplace=True)
test_df.reset_index(drop=True, inplace=True)

# processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-stage1")
train_dataset = IAMDataset(root_dir='nvshu_png_images/',
                           df=train_df,
                           processor=processor)
eval_dataset = IAMDataset(root_dir='nvshu_png_images/',
                           df=test_df,
                           processor=processor)

model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-stage1")

model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
# make sure vocab size is set correctly
model.config.vocab_size = model.config.decoder.vocab_size

# set beam search parameters
model.config.eos_token_id = processor.tokenizer.sep_token_id
model.config.max_length = 64
model.config.early_stopping = True
model.config.no_repeat_ngram_size = 3
model.config.length_penalty = 2.0
model.config.num_beams = 4

cer_metric = evaluate.load("cer")

training_args = Seq2SeqTrainingArguments(
    predict_with_generate=True,
    evaluation_strategy="steps",
    num_train_epochs=200,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    fp16=False, 
    output_dir="./model_save",
    logging_steps=2,
    save_steps=50,
    eval_steps=50,
)

trainer = Seq2SeqTrainer(
    model=model,
    tokenizer=processor.feature_extractor,
    args=training_args,
    compute_metrics=compute_metrics,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=default_data_collator,
)
trainer.train()


# cer, acc = evaluate_model_accuracy(model, processor, eval_dataset)
# print("cer:", cer)
# print("acc:", acc)

