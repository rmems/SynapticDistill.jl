# SPDX-License-Identifier: MIT OR Apache-2.0

module SpikenautReplay

using SynapticDistill
using JSON3

const WIDTH = 16

function load_bank(dir)
    function words(file, count)
        values = read_q88_mem(joinpath(dir, file))
        length(values) == count ||
            throw(ArgumentError("$file must contain $count Q8.8 words"))
        return values
    end
    return (
        weights = permutedims(reshape(words("parameters_weights.mem", WIDTH^2), WIDTH, WIDTH)),
        threshold = words("parameters.mem", WIDTH),
        keep = words("parameters_decay.mem", WIDTH),
    )
end

struct ReplayFrame
    episode::String
    stimulus::Vector{Float32}
    target::Vector{Float32}
end

function load_frames(path)
    frames = ReplayFrame[]
    seen = Set{String}()
    previous_episode = ""
    previous_tick = 0
    open(path) do io
        for (line, text) in enumerate(eachline(io))
            row = JSON3.read(text)
            episode = get(row, :episode_id, nothing)
            tick = get(row, :step_idx, nothing)
            stimulus = get(row, :stimulus, nothing)
            target = get(row, :observed_spikes, nothing)
            location = "$path:$line"
            episode isa AbstractString && !isempty(episode) ||
                throw(ArgumentError("$location needs a nonempty episode_id"))
            tick isa Integer && !(tick isa Bool) && tick >= 0 ||
                throw(ArgumentError("$location needs a nonnegative integer step_idx"))
            if episode == previous_episode
                tick - previous_tick == 1 ||
                    throw(ArgumentError("$location needs consecutive steps within each episode"))
            else
                episode in seen && throw(ArgumentError("$location has an interleaved episode"))
                tick == 0 ||
                    throw(ArgumentError("$location must start the episode at reset (step_idx 0)"))
                push!(seen, episode)
            end
            stimulus isa AbstractVector && length(stimulus) == WIDTH &&
                all(x -> x isa Real && 0 <= x <= 1, stimulus) ||
                throw(ArgumentError("$location needs $WIDTH stimulus values in [0, 1]"))
            target isa AbstractVector && length(target) == WIDTH &&
                all(x -> x isa Integer && (x == 0 || x == 1), target) ||
                throw(ArgumentError("$location needs $WIDTH binary observed_spikes values"))
            push!(frames, ReplayFrame(String(episode), Float32.(stimulus), Float32.(target)))
            previous_episode, previous_tick = episode, tick
        end
    end
    isempty(frames) && throw(ArgumentError("$path contains no replay frames"))
    return frames
end

# Each batch is one tick. Logits are signed distances from the firing threshold.
function lif_step(bank, batch::SpikeBatch, membrane)
    voltage = bank.keep .* membrane .+ bank.weights * batch.spikes
    return (logits = voltage .- bank.threshold, voltage = voltage)
end

softplus(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))

function replay!(bank, frames; rule=nothing)
    membrane = zeros(Float32, WIDTH, 1)
    traces = nothing
    previous_episode = nothing
    mismatches = 0
    for frame in frames
        if frame.episode != previous_episode
            fill!(membrane, 0)
            traces = nothing
            previous_episode = frame.episode
        end
        batch = SpikeBatch(reshape(frame.stimulus, WIDTH, 1), nothing,
                           reshape(frame.target, WIDTH, 1))
        output = lif_step(bank, batch, membrane)
        fired = output.logits .>= 0
        mismatches += count(fired .!= batch.targets)

        if rule !== nothing
            # Smooth logistic loss on the recorded spike bits. The hard firing
            # and reset stay outside autodiff.
            loss(o) = sum(softplus.(o.logits) .- batch.targets .* o.logits) / WIDTH
            _, state = train_step!(bank, batch, loss,
                                   (model, input) -> lif_step(model, input, membrane);
                                   rule, traces)
            traces = state.traces
        end
        membrane .= ifelse.(fired, 0f0, output.voltage)
    end
    return (frames = length(frames), mismatches = mismatches,
            compared_bits = WIDTH * length(frames))
end

function evaluate(bank_dir, train_path, test_path; rule=:ottt)
    rule in (:eprop, :ottt) || throw(ArgumentError("expected eprop or ottt"))
    train = load_frames(train_path)
    test = load_frames(test_path)
    isempty(intersect(Set(f.episode for f in train), Set(f.episode for f in test))) ||
        throw(ArgumentError("train and test must use disjoint episode IDs"))
    bank = load_bank(bank_dir)
    baseline = replay!(bank, test)
    replay!(bank, train; rule)
    return (baseline = baseline, adapted = replay!(bank, test))
end

function main(args)
    length(args) == 4 ||
        throw(ArgumentError("expected BANK_DIR TRAIN.jsonl TEST.jsonl eprop|ottt"))
    result = evaluate(args[1], args[2], args[3]; rule=Symbol(args[4]))
    println(JSON3.write(result))
end

end
