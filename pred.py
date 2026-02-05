import torch
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn as nn
from PIL import Image
import pickle

torch.backends.cudnn.enabled=False
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

with open('vocab.pkl','rb') as f:
    vocab_data=pickle.load(f)

word2idx=vocab_data['word2idx']
idx2word=vocab_data['idx2word']

print('Vocab Size: ',len(word2idx))
print('EOS Index: ',word2idx['<EOS>'])

class Encoder(nn.Module):
    def __init__(self,embed_size):
        super().__init__()
        resnet=models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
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
        self.lstm.flatten_parameters=lambda:None
        self.fc=nn.Linear(hidden_size,vocab_size)
    
    def forward(self,features,captions):
        embeddings=self.embed_size(captions)
        embeddings=torch.cat((features.unsqueeze(1),embeddings),dim=1)
        outputs,_=self.lstm(embeddings)
        return self.fc(outputs)

embed_size=256
hidden_size=256
vocab_size=len(word2idx)

encoder=Encoder(embed_size).to(device)
decoder=Decoder(embed_size,hidden_size,vocab_size).to(device)

encoder.load_state_dict(torch.load('encoder.pth',map_location=device))
decoder.load_state_dict(torch.load('decoder.pth',map_location=device))

encoder.eval()
decoder.eval()

print("Model loaded successfully.")

transoform=transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])

def predict(img_path,max_len=20,min_len=5):
    with torch.no_grad():
        image=Image.open(img_path).convert('RGB')
        image=transoform(image).unsqueeze(0).to(device)
        features=encoder(image)
        caption=[word2idx['<SOS>']]

        for step in range(max_len):
            cap_tensor=torch.tensor(caption).unsqueeze(0).long().to(device)
            outputs=decoder(features,cap_tensor)
            logits=outputs[:,-1,:]
            probs=torch.softmax(logits,dim=1)

            topk=probs.topk(5).indices.squeeze().tolist()

            next_word=None
            for idx in topk:
                if idx==word2idx['<EOS>'] and len(caption)<min_len:
                    continue
                next_word=idx
                break
            if next_word is None:
                next_word=word2idx['<EOS>']
            caption.append(next_word)
            if next_word==word2idx['<EOS>']:
                break
        return ' '.join([idx2word[idx] for idx in caption[1:-1]])
    
if __name__=='__main__':
    caption=predict('2.jpg')
    print(caption)