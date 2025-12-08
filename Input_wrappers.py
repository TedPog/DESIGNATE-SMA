
class Input_signal():
    def __init__(self):
        self.thresh = 5
    def generate(self,user_agent,**kwargs):
        signal = user_agent.WEBSITE_NEED
        if kwargs["STATE"]:
             signal +=  user_agent.STATE
        if kwargs["TRAIT"]:
            signal += user_agent.TRAIT
        ##growing_website need probably doesn't belong here?
        ## also signal processing should be handled in agent itself; this class is just for custom signal generation

        user_agent.input_signal = signal

