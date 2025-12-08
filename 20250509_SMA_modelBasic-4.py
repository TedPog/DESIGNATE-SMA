########################################################
#####       DDP SOCIAL MEDIA BASIC FRAMEWORK       #####
########################################################
#START HERE !!!!
#FIXME:
# Too high  - how damping on agents?
# Choose model
#TODO:
#   DEBUG: Some agents aren't moving?
#   1) Decision level vs utility function table of causal diagram elements
#   2)

# TODO
# REDO Social Exchange
# DDO implementieren
#
#
MESA_VERS = "2.4.0"
### Load necessary packages
from mesa import Agent, Model
from mesa.time import RandomActivation
from mesa.space import MultiGrid
from mesa.datacollection import DataCollector
#from mesa.batchrunner import BatchRunner
import numpy as np
import pandas as pd
import random as random
import os
import matplotlib.pyplot as plt
from matplotlib.path import Path
#import scipy.stats
from Input_wrappers import Input_signal
from Model_wrappers import Base_model
from RMpolicy import RegretMatchingPolicy #TODO: align with Policy class
from policy import UCB1,EpsilonGreedy, HighConfidenceElimination

###-------------DEFINE MODEL VARIABLES -----------------------------------

### MODEL CHARACTERISTICS

WIDTH = 10
HEIGHT = 10

NR_WEBSITE = 10
NR_USERS = 50

### TIME VARIABLES
STEPS = 1000

### CONSTANT VARIABLES
WEB_NEED_INCREASE = 0.1
WEB_NEED_DECREASE = 0.5

TS_WEBSITE_NEED = 25

P_SCROLL = 50       # probability variable that defines how probable it is to scroll, P = 100 % equals scrolling all the time

LR_EXCHANGE = 0.01  # learning rate for social exchange

### USER VARIABLES
STATE = (np.random.normal(loc = 50, scale = 15, size = NR_USERS)).tolist()
TRAIT = (np.random.normal(loc = 50, scale = 15, size = NR_USERS)).tolist()
#test_trait = scipy.stats.truncnorm.rvs((0-50)/20, (100-50)/20, loc = 50, scale = 20, size = 10)
### POLICY PARAMETERS
DECISION_LVL = 1
UTILITY = "NEED" #NEED, STATE, or BOTH
#TODO: create utility callback out of environment utility logic



### DDP VARIABLES

TS_ACCEPT_DDP = 50



class ModelSocialMedia(Model):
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


### --- SETTING AGENTS CHARACTERISTICS --- ###

### Setting up User Agents

#   Initial Values of Experimental Agent
class UserAgent(Agent):
    def __init__(self, unique_id, model,policy=RegretMatchingPolicy()):
        super().__init__(unique_id, model)
        self.unique_id = unique_id

        # user characteristics
        self.website_need = 50
        self.user_state = random.choice(STATE)
        self.user_trait = random.choice(TRAIT)
        self.P_accept = 50
        self.policy = policy
        self.website_behavior = 0
        self.input_signal = 0

        #self.current_website = random.randint(NR_USERS, NR_USERS + NR_WEBSITE)
        self.current_website = random.randint(0, NR_WEBSITE-1)

    def get_P_accept(self):
        self.P_accept = ((100-self.user_trait) + self.user_state) * 0.5
        #print(self.unique_id, self.user_trait, self.user_state, self.P_accept)

    def get_input_signal(self):
        self.model.input_signal.generate(self)

    def growing_website_need(self):
        self.website_need += self.website_need * WEB_NEED_INCREASE
        if self.website_need >= 100:
            self.website_need = 100

    def self_check_website_need(self):
        website_list = model_DDP.get_website_agents_positions()
        website_id = website_list[self.current_website][0]
        website_position = website_list[self.current_website][1]


        if self.website_need >= TS_WEBSITE_NEED:
            #print(self.unique_id, website_id, website_position)
            self.model.grid.move_agent(self, website_position)

            #self.website_behavior = -1

            self.socialMedia_use()

        elif self.website_need < TS_WEBSITE_NEED:
            possible_steps = self.model.grid.get_neighborhood(
                self.pos,
                moore=True,
                include_center=False)
            new_position = self.random.choice(possible_steps)  # choose randomly on of those 8 possible cells

            self.website_behavior = 0

            # choose current website of choice
            self.current_website = random.randint(0, NR_WEBSITE-1)

            # move user agent one step
            self.model.grid.move_agent(self, new_position)


    def socialMedia_use(self):
        if DECISION_LVL:
            # OLD
            if self.P_accept >= TS_ACCEPT_DDP:
                self.do_scroll()

            if self.P_accept < TS_ACCEPT_DDP:
                self.dont_scroll()
        elif not DECISION_LVL:
                # NEW
                if self.policy.select_action():  # (2.8) currently returns 1 if do_scroll, 0 otherwise
                    # TODO: A) policy decision point with 1) website need utility 2) user state and trait utility
                    self.do_scroll()
                else:
                    self.dont_scroll()

    def dont_scroll(self):
        self.website_need -= self.website_need * WEB_NEED_INCREASE
        if UTILITY == "NEED":
            # NEW
            reward = self.website_need * WEB_NEED_DECREASE

        elif UTILITY == "STATE":
            reward = 0
        #self.policy.record(False, reward)
        self.policy.record(reward)
        self.website_behavior = -2


    def do_scroll(self):
        # TODO: Policy decision point with 1) user state and trait, 2)website need
        random_scrollnumber = random.randint(1, 100)

        if DECISION_LVL:
            #NEW
            if self.policy.select_action():
                self.scrolling_consequences()
            else:
                self.watching_consequences()
        elif not DECISION_LVL:
            #OLD
            if random_scrollnumber <= P_SCROLL:
                self.scrolling_consequences()

            # watch content
            elif random_scrollnumber > P_SCROLL:
                self.watching_consequences()


    def scrolling_consequences(self):
        print("scroll")

        self.user_state += self.user_state * 0.01
        if self.user_state > 100:
            self.user_state = 100

        #UTILITY CALCULATION
        if UTILITY == "STATE":
            reward = -self.user_state * 0.01
        elif UTILITY == "NEED":
            reward = 0
        # self.policy.record(True, reward)
        self.policy.record(reward)

        self.website_behavior = -6

    def watching_consequences(self):
        print("watch")

        self.user_state -= self.user_state * 0.01
        if self.user_state < 0:
            self.user_state = 0

        if UTILITY == "STATE":
            reward = self.user_state * 0.01
        elif UTILITY == "NEED":
            reward = 0
        # self.policy.record(True, reward)
        self.policy.record(reward)
        self.website_behavior = -4

    def social_exchange(self):

        pos_cellmates = list(set(self.model.grid.get_cell_list_contents([self.pos])) - set([self]))
        cellmate_ID = []  # list of NFA-SE-difference of cellmates
        cellmates = []  # list of responsive cellmates
        for i in range(0, len(pos_cellmates)):
            cellmate_ID.append(pos_cellmates[i].unique_id)
        for j in range(0, len(cellmate_ID)):
            if cellmate_ID[j] < 10:  # adding responsive cellmates
                cellmates.append(pos_cellmates[j])

        if len(cellmates) == 0:
            pass
        elif len(cellmates) > 0:
            other = self.random.choice(cellmates)  # choose randomly one responsive interaction partner

            trait_mean = (self.user_trait + other.user_trait) * 0.5

            if self.user_trait == other.user_trait:
                pass

            elif self.user_trait > other.user_trait:
                self.user_trait -= LR_EXCHANGE * trait_mean
                other.user_trait += LR_EXCHANGE * trait_mean

            elif self.user_trait < other.user_trait:
                self.user_trait += LR_EXCHANGE * trait_mean
                other.user_trait -= LR_EXCHANGE * trait_mean



    def step(self):
        self.get_P_accept()
        self.growing_website_need()
        self.self_check_website_need()
        #self.social_exchange() #too noisy

class WebsiteAgent(Agent):
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)
        self.pos = None
        self.unique_id = unique_id

    def step(self):
        pass



### -----       RUN THE MODEL   ------ ###


model_DDP = ModelSocialMedia(NR_USERS, NR_WEBSITE, WIDTH, HEIGHT, input_signal=Input_signal())
for i in range(STEPS):
    model_DDP.step()


DDP_test = model_DDP.datacollector.get_agent_vars_dataframe()
UserAgentDataFrame = model_DDP.datacollector.get_agenttype_vars_dataframe(UserAgent)
WebsiteAgentDataFrame = model_DDP.datacollector.get_agenttype_vars_dataframe(WebsiteAgent)

print(UserAgentDataFrame)
print(WebsiteAgentDataFrame)
#####################################################
### ------- plottingplotting --------------------###
soc_ex = False
exp_name = "experiment_EPS1_0_NOSOCIALEXCHANGE_2"
os.makedirs(f"../plots/{exp_name}", exist_ok=True)

## plot all agents
def all_agents_values(user_data):
    for i in range(0, 10):
        agent_plt = user_data.xs(i, level="AgentID")
        #plt.plot(agent_plt.websit, color = "green", marker = "x")
        #plt.plot(agent_plt.rejection_rate, color = "red")
        plt.plot(agent_plt.website_need, label=("Agent-ID " + str(i)), color = "black")
        plt.plot(agent_plt.user_trait, color = "violet")
        plt.plot(agent_plt.user_state, color = "blue")
        plt.plot(agent_plt.P_accept, color = "green")
        plt.plot(agent_plt.website_behavior, color = "grey")
        plt.legend(loc = "best")
        plt.title(f"Agent {i} Characteristics")
        #plt.savefig(f"plots/{exp_name}/agent_{i}_values.png")
    plt.show()

def all_agents_values_websiteneed(user_data):
    for i in range(0, 10):
        agent_plt = user_data.xs(i, level="AgentID")
        #plt.plot(agent_plt.websit, color = "green", marker = "x")
        #plt.plot(agent_plt.rejection_rate, color = "red")
        plt.plot(agent_plt.website_need, label=("Agent-ID " + str(i)), color = "black")
        plt.legend(loc = "best")
        plt.title(f"Agent {i} Characteristics")
        #plt.savefig(f"plots/{exp_name}/agent_{i}_website_need.png")
    plt.show()


def scatter_plots_position(user_positions):
    plt.figure(figsize=(10, 8))

    for idx, (agent_id, trajectory) in enumerate(user_positions.items()):
        x_vals, y_vals = zip(*trajectory)
        plt.scatter(x_vals, y_vals, label=f'User {agent_id}' if idx < NR_USERS else None, alpha=0.5, s = 25, marker = "o")  # Limit labels to 5
    plt.legend(loc='best', bbox_to_anchor=(1.3, 1))
    plt.grid(False)
    #plt.tight_layout()
    plt.show()



#   Erstellen eines Diagramms, in dem Bewegungsprofil eines Agents dargestellt wird
def plot_agent_movements(user_positions, user_first_positions, website_positions):
    """
    Plots the positions of static website agents and the movement trajectories of user agents.

    Parameters:
        user_positions (dict): A dictionary where keys are user agent IDs and values are lists of (x, y) tuples
                               representing the agent's positions at each timestep.
        website_positions (list): A list of (x, y) tuples representing the static positions of website agents.
    """
    plt.figure(figsize=(10, 8))

    # Plot static website positions
    for idx, (x, y) in enumerate(website_positions):
        plt.scatter(x, y, color='black', label='Website' if idx == 0 else "", s=100, marker='o')

    for idx, (x, y) in enumerate(user_first_positions):
        plt.scatter(x, y, color='grey', label='Website' if idx == 0 else "", s=25, marker='x')


    # Plot movement trajectories of user agents
    for idx, (agent_id, trajectory) in enumerate(user_positions.items()):
        x_vals, y_vals = zip(*trajectory)
        plt.plot(x_vals, y_vals, label=f'User {agent_id}' if idx < NR_USERS else None, alpha=0.7)  # Limit labels to 5

    # Add labels and legend
    plt.title("Agent Movements and Website Locations")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
    plt.grid(True)
    #plt.tight_layout()
    plt.show()

def plot_single_agent_movements(user_positions, user_first_positions, website_positions, agent_id_to_plot):
    """
    Plots the positions of static website agents and the movement trajectory of a specific user agent.

    Parameters:
        user_positions (dict): A dictionary where keys are user agent IDs and values are lists of (x, y) tuples
                               representing the agent's positions at each timestep.
        website_positions (list): A list of (x, y) tuples representing the static positions of website agents.
        agent_id_to_plot (int): The ID of the user agent whose movement trajectory you want to plot.
        user_first_positions (list): The starting positions of the user agents.
    """
    plt.figure(figsize=(10, 8))

    # Plot static website positions
    for idx, (x, y) in enumerate(website_positions):
        plt.scatter(x, y, color='red', label='Website' if idx == 0 else "", s=100, marker='o')

    # Plot starting positions of user agents
    for idx, (x, y) in enumerate(user_first_positions):
        plt.scatter(x, y, color='black', label='First Position' if idx == 0 else "", s=25, marker='o')

    # Plot the movement trajectory of the specific user agent
    if agent_id_to_plot in user_positions:
        trajectory = user_positions[agent_id_to_plot]
        x_vals, y_vals = zip(*trajectory)
        plt.plot(x_vals, y_vals, label=f'User {agent_id_to_plot}', alpha=0.5, color='blue')  # Blue for the selected agent

    # Add labels and legend
    plt.title("Agent Movement and Website Locations")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
    plt.grid(True)
    plt.show()

def plot_single_agent_characteristics(agent_id):
    plt.figure(figsize=(10, 8))
    user_data = UserAgentDataFrame.xs(key=agent_id, level="AgentID")  # Replace 0 with your chosen agent's ID

    plt.plot(user_data.index, user_data["website_need"], label="Need", color="black")
    plt.plot(user_data.index, user_data["user_trait"], label="Trait", color="violet")
    plt.plot(user_data.index, user_data["user_state"], label="State", color="blue")
    plt.plot(user_data.index, user_data["P_accept"], label="P_accept", color="green")
    plt.scatter(user_data.index, user_data["website_behavior"], label="P_accept", color="grey")


    # Add labels and legend
    plt.title("Single Agents Characteristics")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
    plt.grid(True)
    plt.show()





# Static website positions
website_positions = []
for pos in WebsiteAgentDataFrame.xs(0, level = "Step")["Position"]:
    website_positions.append(pos)

# first position of users
user_first_positions = []
for pos in UserAgentDataFrame.xs(0, level = "Step")["Position"]:
    user_first_positions.append(pos)

# User positions over time
user_positions = {}
for agent_id, data in UserAgentDataFrame.groupby("AgentID"):
    user_positions[agent_id] = data["Position"].tolist()

# Plot the data
all_agents_values(UserAgentDataFrame)
#all_agents_values_websiteneed(UserAgentDataFrame)

#scatter_plots_position(user_positions)
#plot_agent_movements(user_positions, user_first_positions, website_positions)

plot_single_agent_characteristics(1)
plot_single_agent_movements(user_positions, user_first_positions, website_positions, 1)

plot_single_agent_characteristics(3)
plot_single_agent_movements(user_positions, user_first_positions, website_positions, 3)

plot_single_agent_characteristics(5)
plot_single_agent_movements(user_positions, user_first_positions, website_positions, 5)

plot_single_agent_characteristics(7)
plot_single_agent_movements(user_positions, user_first_positions, website_positions, 7)



