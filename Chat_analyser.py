import pandas as pd
class ChatAnalyser:
    def __init__(self):
        self.messages=[]
    def load_chat(self,file_path):
        with open ('filename.csv','r') as file:                                                                 
            self.messages=file.readlines()
    def analyse_messages(self):
        message_count={}
        for message in self.messages:
            if ':' in message:
                user=message.split(':')[0]
                if user in message_count:
                    message_count[user]+=1
                else:
                    message_count[user]=1
        return message_count
    def analyse_emotions(self):
        emotion_count={'happy':0,'sad':0,'angry':0,'neutral':0,'anxious':0}
        for message in self.messages:
            if 'happy' in message.lower():
                emotion_count['happy']+=1
            elif 'sad' in message.lower():
                emotion_count['sad']+=1
            elif 'angry' in message.lower():
                emotion_count['angry']+=1
            elif 'anxious' in message.lower():
                emotion_count['anxious']+=1
            else:
                emotion_count['neutral']+=1
        return (emotion_count)
if __name__=='__main__':
    analyser=ChatAnalyser()
    analyser.load_chat('chat.txt')
    analysis=analyser.analyse_messages()
    emotions=analyser.analyse_emotions()
    print("Emotion Analysis:",emotions)
    print("Message Analysis:",analysis)