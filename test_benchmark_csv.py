import tempfile, unittest
from pathlib import Path
from benchmark_csv import run

class TigerkBenchmarkTests(unittest.TestCase):
    def test_runs_actual_ag_with_explicit_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)/"data.csv"
            rows=["x,target,split,sample_id"]
            for i in range(40):
                split="train" if i<30 else "test"
                rows.append(f"{i/40:.5f},{i/40:.5f},{split},S{i}")
            data.write_text("\n".join(rows)+"\n",encoding="utf-8")
            result=run(str(Path(__file__).parent),str(data),"target",seed=17,epochs=40)
            self.assertEqual(result["engine"],"Ag")
            self.assertEqual((result["train_n"],result["test_n"]),(30,10))
            self.assertEqual(result["split_method"],"explicit CSV split")
            self.assertTrue(all(row["split"]=="test" for row in result["predictions"]))
            self.assertTrue(all(0<=row["predicted"]<=1 for row in result["predictions"]))


    def test_scales_arbitrary_target_from_train_only_and_reports_original_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)/"wide-target.csv"
            rows=["x,target,split,sample_id"]
            for i in range(40):
                split="train" if i<30 else "test"
                target=100.0+i*2 if split=="test" else 40.0+i
                rows.append(f"{i/40:.5f},{target:.3f},{split},W{i}")
            data.write_text("\n".join(rows)+"\n",encoding="utf-8")
            result=run(str(Path(__file__).parent),str(data),"target",seed=9,epochs=40)
            self.assertEqual(result["target_scaling"]["min"],40.0)
            self.assertEqual(result["target_scaling"]["max"],69.0)
            self.assertEqual(result["target_scaling"]["reported_units"],"original target units")
            self.assertTrue(all(row["actual"]>=100 for row in result["predictions"]))
            self.assertTrue(all(40<=row["predicted"]<=69 for row in result["predictions"]))

if __name__=="__main__": unittest.main()
