class Text(object):
    def __init__(self,name) :
        self.name=name

    def __or__(self,other):
        return Sequence(self,other)
    
    def __str__(self):
        return f"Text({self.name})"
    

class Sequence(object):
    def __init__(self,*args):
        self.Sequences=[]
        for arg in args:
            self.Sequences.append(arg)
    
    def __or__(self,other):
        self.Sequences.append(other)
        return self
    
    def run(self):
        for seq in self.Sequences:
            print(seq)
        

if __name__ == '__main__':
    A=Text("a")
    B=Text("b")
    C=Text("c")
    
    D=A | B | C
    D.run()
    print(D)