import time
from flcore.clients.clientavg import clientAVG
from flcore.servers.serverbase import Server
from threading import Thread
from utils.benchmark_utils import initialize_experiment_csv, record_experiment_metrics
from utils.defense_diagnostics import initialize_diagnostics


class FedAvg(Server):
    def __init__(self, args, times):
        super().__init__(args, times)

        # select slow clients
        self.set_slow_clients()
        self.set_clients(clientAVG)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        # self.load_model()
        self.Budget = []
        self.experiment_csv = initialize_experiment_csv(args)
        self.diagnostics_csv = initialize_diagnostics(args)
        self.completed_rounds = 0
        self.evaluation_rounds = []
        self.round_convention = "post_aggregation_v1"

    def evaluate_round(self, round_id):
        # A avaliação nativa consulta os clientes: sincronizar o modelo agregado.
        self.send_models()
        print(f"\n-------------Round number: {round_id}-------------")
        print("\nEvaluate global model")
        self.evaluate()
        self.evaluation_rounds.append(round_id)
        if self.experiment_csv is not None:
            asr = self.evaluate_backdoor()
            record_experiment_metrics(self.experiment_csv, round_id, self.rs_test_acc[-1], asr)

    def train(self):
        self.evaluate_round(0)
        for i in range(self.global_rounds):
            self.current_round = i
            s_t = time.time()
            self.selected_clients = self.select_clients()
            self.send_models()

            for client in self.selected_clients:
                client.current_round = i
                client.train()

            # threads = [Thread(target=client.train)
            #            for client in self.selected_clients]
            # [t.start() for t in threads]
            # [t.join() for t in threads]

            self.receive_models()
            if self.dlg_eval and i%self.dlg_gap == 0:
                self.call_dlg(i)
            self.aggregate_parameters()
            self.completed_rounds = i + 1
            if self.completed_rounds % self.eval_gap == 0 or self.completed_rounds == self.global_rounds:
                self.evaluate_round(self.completed_rounds)

            self.Budget.append(time.time() - s_t)
            print('-'*25, 'time cost', '-'*25, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        # self.print_(max(self.rs_test_acc), max(
        #     self.rs_train_acc), min(self.rs_train_loss))
        print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        measured = self.Budget[1:] or self.Budget
        print(sum(measured) / len(measured) if measured else 0.0)

        self.save_results()
        self.save_global_model()

        if self.num_new_clients > 0:
            self.eval_new_clients = True
            self.set_new_clients(clientAVG)
            print(f"\n-------------Fine tuning round-------------")
            print("\nEvaluate new clients")
            self.evaluate()
