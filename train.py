import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset,DataLoader
from PIL import Image
import os
from collections import Counter
from tqdm import tqdm
import nltk
import pickle

nltk.download('punkt')
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')
torch.cuda.empty_cache()

def load_caps(caption_file):
    captions={}
    with open(caption_file,'r',encoding='utf-8') as f:
        next(f)
        for line in f:
            line=line.strip()
            if not line:
                continue
            img_id,caption=line.split(',',1)
            if img_id not in captions:
                captions[img_id]=[]
            captions[img_id].append(caption.lower())
    return captions

class Vocabulary:
    def __init__(self,freq_th):
        self.freq_th=freq_th
        self.word2idx={"<PAD>":0,"<SOS>":1,"<EOS>":2,"<UNK>":3}
        self.idx2word={idx:word for word,idx in self.word2idx.items()}
    
    def build_vocab(self,sentences):
        freq=Counter()
        idx=4
        for sentence in sentences:
            for word in nltk.word_tokenize(sentence):
                freq[word]+=1
                if freq[word]==self.freq_th:
                    self.word2idx[word]=idx
                    self.idx2word[idx]=word
                    idx+=1
    def num(self,text):
        return [
            self.word2idx.get(word,self.word2idx['<UNK>'])
            for word in nltk.word_tokenize(text)
        ]

class Flickr8k(Dataset):
    def __init__(self,root_dir,data,voacb,transform):
        self.root_dir=root_dir
        self.data=data
        self.vocab=voacb
        self.transform=transform

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self,idx):
        img,caption=self.data[idx]
        img=Image.open(os.path.join(self.root_dir,img)).convert('RGB')
        img=self.transform(img)

        cap=[self.vocab.word2idx['<SOS>']]
        cap+=self.vocab.num(caption)
        cap.append(self.vocab.word2idx['<EOS>'])
        return img,torch.tensor(cap)

def collate_fn(batch):
    imgs,cap=zip(*batch)
    imgs=torch.stack(imgs,0)
    cap=nn.utils.rnn.pad_sequence(cap,batch_first=True)
    return imgs,cap

transform=transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
])

class Encoder(nn.Module):
    def __init__(self,embed_size):
        super().__init__()
        resnet=models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        for param in resnet.parameters():
            param.requires_grad=False
        self.resnet=nn.Sequential(*list(resnet.children())[:-1])
        self.fc=nn.Linear(resnet.fc.in_features,embed_size)
    
    def forward(self,x):
        x=self.resnet(x)
        x=x.view(x.size(0),-1)
        return self.fc(x)

class Decoder(nn.Module):
    def __init__(self,embed_size,hidden_size,vocab_size):
        super().__init__()
        self.embed_size=nn.Embedding(vocab_size,embed_size)
        self.lstm=nn.LSTM(embed_size,hidden_size,batch_first=True)
        self.fc=nn.Linear(hidden_size,vocab_size)
    
    def forward(self,features,captions):
        embeddings=self.embed_size(captions)
        embeddings=torch.cat((features.unsqueeze(1),embeddings),dim=1)
        outputs,_=self.lstm(embeddings)
        return self.fc(outputs)

caption_file='captions.txt'
img_folder='Images'
data=load_caps(caption_file)
all=[]
for caps in data.values():
    all.extend(caps)

vocab=Vocabulary(freq_th=3)
vocab.build_vocab(all)

pairs=[]
for img,cap in data.items():
    for c in cap:
        pairs.append((img,c))
    
dataset=Flickr8k(img_folder,pairs,vocab,transform)
dataloader=DataLoader(dataset,batch_size=16,shuffle=True,collate_fn=collate_fn)

embed_size=256
hidden_size=256
vocab_size=len(vocab.word2idx)

encoder=Encoder(embed_size).to(device)
decoder=Decoder(embed_size,hidden_size,vocab_size).to(device)

criterion=nn.CrossEntropyLoss(ignore_index=0)
optimizer=torch.optim.Adam(list(encoder.fc.parameters())+list(decoder.parameters()),lr=3e-4)

epochs=25
for epoch in range(epochs):
    total_loss=0
    encoder.train()
    decoder.train()
    encoder.resnet.eval()
    
    for imgs,caps in tqdm(dataloader):
        imgs,caps=imgs.to(device),caps.to(device)
        features=encoder(imgs)
        outputs=decoder(features,caps[:,:-1])
        outputs=outputs[:,1:,:]

        loss=criterion(outputs.reshape(-1,vocab_size),caps[:,1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss+=loss.item()
    print(f'Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(dataloader):.4f}')

torch.save(encoder.state_dict(),'encoder.pth')
torch.save(decoder.state_dict(),'decoder.pth')

with open('vocab.pkl','wb') as f:
    pickle.dump({
        'word2idx':vocab.word2idx,
        'idx2word':vocab.idx2word
    },f)
print("Training complete and models saved.")