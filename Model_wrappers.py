
from mesa import Agent, Model
from mesa.time import RandomActivation
from mesa.space import MultiGrid
from mesa.datacollection import DataCollector
import random
from RMpolicy import RegretMatchingPolicy #TODO: align with Policy class
from policy import UCB1,EpsilonGreedy, HighConfidenceElimination

class Base_model(Model):
    def __init__(self, user_number, website_number, width, height,input_signal):
        super().__init__(user_number, website_number, width, height)
        self.user_number = user_number  # number of user agents
        self.website_number = website_number    # number of experimental agents
        self.grid = MultiGrid(width, height, False)     # size of grid
        self.schedule = RandomActivation(self)
        self.running = True
        self.input_signal = input_signal


        # Get all possible grid cell positions and shuffle them
        all_positions = [(x, y) for x in range(width) for y in range(height)]
        random.shuffle(all_positions)

        # create control agents
        for i in range(self.user_number):
            #a = UserAgent(i, self,policy=EpsilonGreedy(0.1))
            #a = UserAgent(i, self,policy=UCB1())
            a = UserAgent(i, self, policy=HighConfidenceElimination())
            self.schedule.add(a)
            pos = all_positions.pop()  # Get a unique position
            self.grid.place_agent(a, pos)   # adding coordinates



        # create website agents
        # adopted range - experimental agents always assigned to the "last" unique-ids
        for j in range(self.user_number, (self.user_number + self.website_number)):
            b = WebsiteAgent(j, self)
            self.schedule.add(b)
            pos = all_positions.pop()  # Get a unique position
            self.grid.place_agent(b, pos)       # adding coordinate to agent

            # add Mesa-DataCollector:
            # model level: storage of defined model-collector variables
            # agent-level: storage of agent_variables
            # and position at each step for each agent
        self.datacollector = DataCollector(
            model_reporters={},
            agent_reporters={"website_need": "website_need",
                            "Position": "pos",
                            "user_state": "user_state",
                            "user_trait": "user_trait",
                            "P_accept": "P_accept",
                            "website_behavior": "website_behavior",
                            "current_website": "current_website"
                            },
            agenttype_reporters={UserAgent: {"website_need": "website_need",
                                            "Position": "pos",
                                            "user_state": "user_state",
                                            "user_trait": "user_trait",
                                            "P_accept": "P_accept",
                                            "website_behavior": "website_behavior",
                                            "current_website": "current_website"
                                            },
                                WebsiteAgent: {"Position": "pos"
                                                }})

    def get_website_agents_positions(self):
        """Get a list of tuples (unique_id, position) for all StaticAgents."""
        website_agents_positions = []
        for cell in self.grid.coord_iter():
            cell_content, position = cell
            for agent in cell_content:
                if isinstance(agent, WebsiteAgent):
                    website_agents_positions.append((agent.unique_id, position))
        sorted(website_agents_positions)
        return website_agents_positions


    def get_user_agents_positions(self):
        """Get a list of tuples (unique_id, position) for all StaticAgents."""
        user_agents_positions = []
        for cell in self.grid.coord_iter():
            cell_content, position = cell
            for agent in cell_content:
                if isinstance(agent, UserAgent):
                    user_agents_positions.append((agent.unique_id, position))
        sorted(user_agents_positions)
        return user_agents_positions

    # one iteration of the model
    def step(self):
        self.datacollector.collect(self)
        self.schedule.step()

