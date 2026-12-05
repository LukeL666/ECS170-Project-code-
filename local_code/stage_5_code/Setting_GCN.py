from local_code.base_class.setting import setting

class Setting_GCN(setting):
    def __init__(self, sName="Setting_GCN", sDescription="GCN Node Classification"):
        self.setting_name = sName
        self.setting_description = sDescription
        self.dataset = None
        self.method = None
        self.result = None
        self.evaluate = None

    def load_run_save_evaluate(self):
        data = self.dataset.load()
        
        preds, labels = self.method.run(data, data)
        
        metrics = self.evaluate.evaluate(preds, labels)

        self.result.save(metrics=metrics, history=self.method.history)
        
        return metrics