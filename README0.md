Image Captioning using CNN–LSTM

This project implements an Image Captioning system using a CNN encoder (ResNet-50) and an LSTM decoder, trained on the Flickr8k dataset.
Given an image, the model generates a natural-language description of the scene.

1.Model Architecture
Encoder (CNN):

 -ResNet-50 (pretrained on ImageNet)

 -Last fully connected layer removed

 -Output feature vector projected to embed_size = 256

 -All ResNet weights are frozen during training

Decoder (LSTM):

 -Embedding layer → 256

 -LSTM with hidden size 256

 -Linear layer maps hidden state to vocabulary size

 -Generates one word at a time


2.Special tokens used

Token	Purpose
<PAD>	Padding
<SOS>	Start of sentence
<EOS>	End of sentence
<UNK>	Unknown word

Words appearing fewer than 3 times are replaced with <UNK>

Vocabulary is saved as vocab.pkl

3.Dataset

 -Flickr8k

 -Each image has multiple captions

 -All captions are used during training

4.Training Script
 Steps Performed:

 -Load captions from captions.txt

 -Build vocabulary

 -Create (image, caption) pairs

 -Pad captions using a custom collate_fn

 -Train Encoder + Decoder using teacher forcing

 -Save: encoder.pth, decoder.pth, vocab.pkl

5.Loss Function and Optimizer
 nn.CrossEntropyLoss(ignore_index=0) --> (Ignores <PAD> tokens during training)
 Adam(lr = 3e-4) --> Only trains: Encoder FC layer,Entire Decoder

6.Inference Script (predict.py)
What It Does:

 -Loads trained models and vocabulary

 -Processes a single image

 -Generates a caption word-by-word

Decoding Strategy:

 -Greedy decoding with Top-K filtering (k = 5)

 -Prevents <EOS> from appearing too early

 -Stops when: <EOS> is generated, max_len is reached


7.Pretrained Models & Vocabulary:

Trained model weights and vocabulary files (.pth, .pkl) are not included in this repository due to size constraints.

To use the trained model:

i. Run train.py to generate:
   -encoder.pth
   -decoder.pth
   -vocab.pkl