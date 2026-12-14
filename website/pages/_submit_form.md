## Submit your world model

Scored your own world model with `benchmarks/fidelity.py`? Send the result here and it will be checked and added to the table above. You can also open a [leaderboard submission issue](https://github.com/CLICKPCLICK/modo-sim/issues/new?template=leaderboard_submission.yml) on GitHub.

<form action="https://send.pageclip.co/TqtYKQxfneMQpcnae4pwBrDZcfe81Ahu/leaderboard-submission" class="pageclip-form modo-form" method="post">
  <input type="hidden" name="form_type" value="leaderboard">
  <label>World model name <input type="text" name="model_name" required></label>
  <label>Task
    <select name="task">
      <option>ModoPushT-v0, GPU track (50 seeds)</option>
      <option>ModoPushT-v0, CPU track (20 seeds)</option>
      <option>ModoPushT-v0, 10-policy mixed pool</option>
      <option>ModoPushL-v0</option>
      <option>ModoPushTPosts-v0</option>
    </select>
  </label>
  <label>Spearman <input type="text" name="spearman" placeholder="e.g. 0.91"></label>
  <label>MMRV <input type="text" name="mmrv" placeholder="e.g. 0.020"></label>
  <label>Link to code or weights <input type="url" name="code_url" placeholder="https://" required></label>
  <label>Link to the fidelity JSON output <input type="url" name="results_url" placeholder="https://"></label>
  <label>Your email (to contact you about the result) <input type="email" name="email" required></label>
  <label>Notes <textarea name="notes" rows="3"></textarea></label>
  <button type="submit" class="pageclip-form__submit md-button md-button--primary"><span>Submit result</span></button>
</form>
